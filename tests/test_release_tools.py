"""Checkpoint export, stats migration, launch preflight and loader options."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import export_checkpoint  # noqa: E402
import migrate_stats  # noqa: E402
import preflight  # noqa: E402
import rtc_parity_check  # noqa: E402
import server_parity_check  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def training_run(tmp_path):
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    config = {
        "seed": 7,
        "run_id": "internal-run-name",
        "output_dir": "/private/output",
        "framework": {
            "name": "LegacyName",
            "qwenvl": {"base_vlm": "/private/backbone", "max_pixels": None},
            "action_model": {"action_dim": 40, "state_dim": 37, "action_horizon": 50},
            "unused_head": {"enabled": True},
        },
        "datasets": {"vla_data": {
            "action_mode": "abs",
            "image_size": [224, 224],
            "robot_type": "old_robot",
            "dataset_path": "/private/data",
            "unified_stats_path": "/private/data/meta/stats.json",
        }},
        "trainer": {"repeated_diffusion_steps": 4, "max_train_steps": 10, "pretrained_checkpoint": "/private/ckpt"},
        "wandb_project": "private",
    }
    (run / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(config)))
    (run / "dataset_statistics.json").write_text('{"robot": {"action": {"q01": [0.5]}}}\n')
    state = {
        "qwen_vl_interface.w": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "unused_head.a": torch.ones(2),
        "action_model.b": torch.full((3,), 2.5),
        "unused_head.c": torch.zeros(1),
    }
    ckpt = run / "checkpoints" / "steps_10_pytorch_model.pt"
    torch.save(state, ckpt)
    return ckpt, state


def test_export_checkpoint_drops_prefix_and_keeps_tensors(training_run, tmp_path):
    ckpt, state = training_run
    run = ckpt.parent.parent
    before = {p.name: _sha(p) for p in (ckpt, run / "config.yaml", run / "dataset_statistics.json")}
    out = tmp_path / "bundle"
    export_checkpoint.main([
        "--checkpoint", str(ckpt), "--output", str(out), "--drop-prefix", "unused_head.",
        "--set", "framework.qwenvl.base_vlm=Qwen/Qwen3-VL-2B-Instruct",
        "--set", "datasets.vla_data.robot_type=humanoid_local_root",
    ])

    exported = torch.load(out / "checkpoints" / ckpt.name, weights_only=True)
    assert list(exported) == ["qwen_vl_interface.w", "action_model.b"]
    for key, value in exported.items():
        assert value.dtype == state[key].dtype
        assert torch.equal(value, state[key])

    cfg = OmegaConf.to_container(OmegaConf.load(out / "config.yaml"))
    assert cfg == {
        "seed": 7,
        "framework": {
            "qwenvl": {"base_vlm": "Qwen/Qwen3-VL-2B-Instruct", "max_pixels": None},
            "action_model": {"action_dim": 40, "state_dim": 37, "action_horizon": 50},
        },
        "datasets": {"vla_data": {"action_mode": "abs", "image_size": [224, 224],
                                  "robot_type": "humanoid_local_root"}},
        "trainer": {"repeated_diffusion_steps": 4},
    }
    assert (out / "dataset_statistics.json").read_bytes() == (run / "dataset_statistics.json").read_bytes()
    assert before == {p.name: _sha(p) for p in (ckpt, run / "config.yaml", run / "dataset_statistics.json")}


def test_export_checkpoint_rejects_bad_requests(training_run, tmp_path):
    ckpt, _ = training_run
    with pytest.raises(ValueError, match="matched no tensors"):
        export_checkpoint.main(["--checkpoint", str(ckpt), "--output", str(tmp_path / "a"), "--drop-prefix", "nope."])
    with pytest.raises(ValueError, match="must not contain"):
        export_checkpoint.main(["--checkpoint", str(ckpt), "--output", str(ckpt.parent.parent)])
    export_checkpoint.main(["--checkpoint", str(ckpt), "--output", str(tmp_path / "b")])
    with pytest.raises(FileExistsError):
        export_checkpoint.main(["--checkpoint", str(ckpt), "--output", str(tmp_path / "b")])


def test_exported_bundle_loads_strictly(training_run, tmp_path):
    from posttrain.train.trainer_tools import TrainerUtils

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qwen_vl_interface = torch.nn.Module()
            self.qwen_vl_interface.register_parameter("w", torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16)))
            self.action_model = torch.nn.Module()
            self.action_model.register_parameter("b", torch.nn.Parameter(torch.zeros(3)))

    ckpt, state = training_run
    with pytest.raises(RuntimeError):
        TrainerUtils.load_checkpoint_weights(Policy(), str(ckpt), reload_modules="")
    out = tmp_path / "bundle"
    export_checkpoint.main(["--checkpoint", str(ckpt), "--output", str(out), "--drop-prefix", "unused_head."])
    model = TrainerUtils.load_checkpoint_weights(Policy(), str(out / "checkpoints" / ckpt.name), reload_modules="")
    assert torch.equal(model.action_model.b.detach(), state["action_model.b"])


def _stats():
    block = {"q01": [0.1, 0.2], "q99": [0.9, 1.0 / 3.0]}
    return {
        "abs": {"action": block},
        "old_profile": {"action": {"q01": [-0.123456789012345], "q99": [1e-17]}},
        "__old_provenance__": {"method": "exact_full", "state_ref": True, "chunk_size": 50},
        "delta": {"action": block},
    }


def test_migrate_stats_renames_keys_and_keeps_values(tmp_path):
    src, dst = tmp_path / "old.json", tmp_path / "meta" / "stats_local_root.json"
    src.write_text(json.dumps(_stats()))
    migrate_stats.main(["--input", str(src), "--output", str(dst),
                        "--profile-key", "old_profile", "--provenance-key", "__old_provenance__"])
    out = json.loads(dst.read_text())
    expected = _stats()
    assert list(out) == ["abs", "local_root", "__local_root_provenance__", "delta"]
    assert out["local_root"] == expected["old_profile"]
    assert out["__local_root_provenance__"] == expected["__old_provenance__"]
    assert out["abs"] == expected["abs"] and out["delta"] == expected["delta"]
    with pytest.raises(FileExistsError):
        migrate_stats.main(["--input", str(src), "--output", str(dst), "--profile-key", "old_profile"])
    with pytest.raises(KeyError):
        migrate_stats.migrate(_stats(), "missing", None)
    with pytest.raises(KeyError):
        migrate_stats.migrate({**_stats(), "local_root": {}}, "old_profile", None)


def test_migrate_stats_walks_union(tmp_path):
    union = tmp_path / "union"
    for root in (union, union / "sources" / "a", union / "sources" / "b"):
        (root / "meta").mkdir(parents=True)
    (union / "union_manifest.json").write_text(json.dumps(
        {"format": "virtual_lerobot_union_v1", "components": ["sources/a", "sources/b"]}))
    for root in (union, union / "sources" / "a"):
        (root / "meta" / "old.json").write_text(json.dumps(_stats()))
    migrate_stats.main(["--dataset", str(union), "--input-name", "meta/old.json", "--profile-key", "old_profile"])
    assert "local_root" in json.loads((union / "meta" / "stats_local_root.json").read_text())
    assert "local_root" in json.loads((union / "sources/a/meta/stats_local_root.json").read_text())
    assert not (union / "sources/b/meta/stats_local_root.json").exists()


def _segments():
    return {
        "dof_pos": {"start": 0, "end": 29},
        "other": {"start": 29, "end": 48},
        "gripper": {"start": 48, "end": 50},
        "gmr_root_pos": {"start": 50, "end": 53},
        "gmr_root_rot": {"start": 53, "end": 57, "quaternion_order": "wxyz"},
    }


def _write_lerobot_root(root: Path, provenance: dict | None):
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"features": {"observation.images.cam": {}}}))
    (root / "meta" / "modality.json").write_text(json.dumps({
        "state": _segments(), "action": _segments(),
        "video": {"head_left": {"original_key": "observation.images.cam"}},
    }))
    block = {"q01": [0.0] * 57, "q99": [1.0] * 57}
    stats = {"abs": {"action": block, "observation.state": block}, "local_root": {"action": block}}
    if provenance is not None:
        stats["__local_root_provenance__"] = provenance
    (root / "meta" / "stats_local_root.json").write_text(json.dumps(stats))


@pytest.fixture
def launch_inputs(tmp_path):
    backbone = tmp_path / "backbone"
    backbone.mkdir()
    (backbone / "config.json").write_text("{}")
    (backbone / "model.safetensors").write_bytes(b"")
    ckpt = tmp_path / "policy.pt"
    ckpt.write_bytes(b"")
    return backbone, ckpt


def _preflight_args(dataset, backbone, ckpt, exact="1"):
    return ["--dataset-path", str(dataset), "--base-vlm", str(backbone), "--checkpoint", str(ckpt),
            "--require-exact-stats", exact]


def test_preflight_accepts_valid_dataset(tmp_path, launch_inputs):
    backbone, ckpt = launch_inputs
    root = tmp_path / "data"
    _write_lerobot_root(root, {"method": "exact_full", "state_ref": True, "chunk_size": 50})
    assert preflight.main(_preflight_args(root, backbone, ckpt)) == 0


def test_preflight_rejects_contract_violations(tmp_path, launch_inputs):
    backbone, ckpt = launch_inputs
    unmarked = tmp_path / "unmarked"
    _write_lerobot_root(unmarked, None)
    with pytest.raises(AssertionError, match="provenance"):
        preflight.main(_preflight_args(unmarked, backbone, ckpt))
    assert preflight.main(_preflight_args(unmarked, backbone, ckpt, exact="0")) == 0

    wrong_chunk = tmp_path / "wrong_chunk"
    _write_lerobot_root(wrong_chunk, {"method": "exact_full", "state_ref": True, "chunk_size": 16})
    with pytest.raises(AssertionError, match="chunk_size"):
        preflight.main(_preflight_args(wrong_chunk, backbone, ckpt))

    legacy = tmp_path / "legacy"
    _write_lerobot_root(legacy, {"method": "exact_full", "state_ref": True, "chunk_size": 50})
    (legacy / "meta" / "stats_local_root.json").rename(legacy / "meta" / "stats_other.json")
    with pytest.raises(AssertionError, match="Missing unified stats"):
        preflight.main(_preflight_args(legacy, backbone, ckpt))

    with pytest.raises(AssertionError):
        preflight.main(_preflight_args(unmarked, backbone, ckpt) + ["--robot-type", "other"])
    with pytest.raises(FileNotFoundError):
        preflight.main(_preflight_args(unmarked, backbone, tmp_path / "missing.pt", exact="0"))


def test_train_launcher_is_valid_bash():
    subprocess.run(["bash", "-n", str(REPO / "scripts" / "train.sh")], check=True)


def test_backbone_attention_implementation_is_configurable(monkeypatch):
    from posttrain.model import qwen3_vl

    seen = []

    class Stop(Exception):
        pass

    def fake_from_pretrained(model_id, **kwargs):
        seen.append((model_id, kwargs["attn_implementation"]))
        raise Stop

    monkeypatch.setattr(qwen3_vl.Qwen3VLForConditionalGeneration, "from_pretrained", fake_from_pretrained)
    for qwenvl, expected in (
        ({"base_vlm": "m"}, "flash_attention_2"),
        ({"base_vlm": "m", "attn_implementation": None}, "flash_attention_2"),
        ({"base_vlm": "m", "attn_implementation": "sdpa"}, "sdpa"),
    ):
        with pytest.raises(Stop):
            qwen3_vl.Qwen3VLInterface(OmegaConf.create({"framework": {"qwenvl": qwenvl}}))
        assert seen[-1] == ("m", expected)


@pytest.mark.parametrize("module_name", ["posttrain.server.sync_infer", "posttrain.server.inference_rtc"])
def test_load_policy_base_vlm_binds_model_loader(monkeypatch, module_name):
    import importlib

    module = importlib.import_module(module_name)
    captured = {}

    class FakeHumanoidPolicy:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop")

    monkeypatch.setattr(module, "HumanoidPolicy", FakeHumanoidPolicy)
    with pytest.raises(RuntimeError, match="stop"):
        module.load_policy("ckpt.pt", device="cpu", base_vlm="/local/qwen")
    loader = captured["model_loader"]
    assert loader.func is module.load_model and loader.keywords == {"base_vlm": "/local/qwen"}
    with pytest.raises(ValueError):
        module.load_policy("ckpt.pt", base_vlm="/local/qwen", model_loader=lambda *a, **k: None)


def test_server_parity_compare_fails_on_missing_fields(tmp_path):
    arrays = {name: np.zeros(2, np.float32) for name in server_parity_check.COMPARED}
    reference = tmp_path / "ref.npz"
    np.savez(reference, **arrays)
    assert server_parity_check.compare(arrays, str(reference), 0.0) == 0
    partial = dict(arrays)
    partial.pop("model_actions")
    assert server_parity_check.compare(partial, str(reference), 0.0) == 2
    np.savez(reference, **partial)
    assert server_parity_check.compare(arrays, str(reference), 0.0) == 2
    shifted = {**arrays, "actions": np.ones(2, np.float32)}
    np.savez(reference, **arrays)
    assert server_parity_check.compare(shifted, str(reference), 0.0) == 2


def _rtc_recording(path: Path, source: str, checkpoint: str, value: float):
    cases = ("off_native", "off_native_next", "off_repeat")
    fields = ("state_raw", "state_model", "normalized_actions", "model_actions", "actions")
    np.savez(path, **{f"{c}/{f}": np.full(3, value, np.float32) for c in cases for f in fields})
    path.with_suffix(".json").write_text(json.dumps({
        "protocol": 0, "seed": 42, "checkpoint": checkpoint, "statuses": {c: {} for c in cases},
        "rtc_metadata": {"schema_id": "s"}, "source": {"python_sha256": source},
    }))


def test_rtc_parity_compare_allows_declared_metadata_only(tmp_path):
    ref, cand, report = tmp_path / "ref.npz", tmp_path / "cand.npz", tmp_path / "r.json"
    _rtc_recording(ref, "a", "/old/ckpt.pt", 0.5)
    _rtc_recording(cand, "b", "/new/ckpt.pt", 0.5)
    assert rtc_parity_check.compare(ref, cand, report) == 2
    assert json.loads(report.read_text())["metadata_differences"] == ["checkpoint"]
    assert rtc_parity_check.compare(ref, cand, report, ("checkpoint",)) == 0
    assert json.loads(report.read_text())["allowed_metadata_differences"] == ["checkpoint"]
    _rtc_recording(cand, "b", "/new/ckpt.pt", 0.25)
    assert rtc_parity_check.compare(ref, cand, report, ("checkpoint",)) == 2
