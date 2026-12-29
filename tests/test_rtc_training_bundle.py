# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Run-config and historical bundle compatibility for the RTC trainer."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from posttrain.model.checkpoint_bundle import RTCError, load_checkpoint_bundle
from posttrain.train.config_tracker import wrap_config
from posttrain.train.rtc_manifest import save_training_checkpoint, validate_rtc_training_inputs

ROOT = Path(__file__).resolve().parents[1]


def recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("RTC_VERIFIED_GRIPPER_SEMANTICS", "synthetic fixture, left then right")
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs/train_humanoid.yaml"),
                          OmegaConf.load(ROOT / "configs/rtc_humanoid.yaml"))
    data = tmp_path / "data"
    (data / "meta").mkdir(parents=True)
    cfg.datasets.vla_data.dataset_path = str(data)
    cfg.output_dir = str(tmp_path / "run")
    cfg.framework.qwenvl.base_vlm = "/models/Qwen3-VL-2B-Instruct"
    return cfg


def test_mid_and_final_training_exports_can_be_read_by_a_fresh_loader(tmp_path, monkeypatch):
    cfg = recipe(tmp_path, monkeypatch)
    run = Path(cfg.output_dir)
    (run / "checkpoints").mkdir(parents=True)
    stats_path = run / "dataset_statistics.json"
    stats_path.write_text('{"robot": {"state": {}, "action": {}}}')
    model = SimpleNamespace(action_model=SimpleNamespace(
        rtc=SimpleNamespace(enabled=True, max_prefix_length=10)))
    config = wrap_config(cfg)
    state = {"w": torch.tensor([1., 2.])}
    paths = (run / "checkpoints/steps_5_pytorch_model.pt", run / "final_model/pytorch_model.pt")
    for path in paths:
        save_training_checkpoint(state, path, config=config, model=model, normalization=stats_path)
    for path in paths:
        bundle = load_checkpoint_bundle(path)
        assert bundle.selected_mode == "trained" and bundle.source == "checkpoint_config"
        assert bundle.training_rtc["max_prefix_steps"] == 10
        assert bundle.contract["state_gripper_semantics"] == "synthetic fixture, left then right"
        assert bundle.normalization_path == stats_path
        assert "python_tree_sha256:" in bundle.config["training_source_identity"]
        assert torch.equal(torch.load(path, weights_only=True)["w"], torch.tensor([1., 2.]))
    with pytest.raises(FileExistsError):
        save_training_checkpoint(state, paths[0], config=config, model=model, normalization=stats_path)


def test_rtc_safetensors_preserves_tied_and_noncontiguous_weights(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    cfg = recipe(tmp_path, monkeypatch)
    run = Path(cfg.output_dir)
    run.mkdir()
    stats = run / "dataset_statistics.json"
    stats.write_text('{"robot": {}}')
    model = SimpleNamespace(action_model=SimpleNamespace(
        rtc=SimpleNamespace(enabled=True, max_prefix_length=10)))
    tied = torch.arange(12.).reshape(3, 4)
    state = {"embedding.weight": tied, "lm_head.weight": tied, "projection.weight": tied.T}
    path = run / "final_model/model.safetensors"
    save_training_checkpoint(state, path, config=cfg, model=model, normalization=stats)
    assert load_checkpoint_bundle(path).selected_mode == "trained"
    actual = load_file(str(path))
    assert actual.keys() == state.keys()
    for name in state:
        assert torch.equal(actual[name], state[name])


@pytest.mark.parametrize("invalid", [None, "num_files_bad", "selection", "unified_stats_path", "mode", "provenance"])
def test_rtc_stats_preflight_uses_effective_training_stats(tmp_path, monkeypatch, invalid):
    cfg = recipe(tmp_path, monkeypatch)
    root = Path(cfg.datasets.vla_data.dataset_path)
    provenance = dict(method="native_exact_full_valid_ranges", state_ref=True, chunk_size=50,
                      num_files_bad=int(invalid == "num_files_bad"), selection_sha256="ab" * 32)
    profiles = {"local_root": {}}
    if invalid != "mode":
        profiles["abs"] = {}
    if invalid != "provenance":
        profiles["__local_root_provenance__"] = provenance
    stats = json.dumps(profiles)
    (root / "meta/stats_local_root.json").write_text(stats)
    (root / "READY").write_text(json.dumps({"selection_sha256": "ba" * 32 if invalid == "selection" else "ab" * 32}))
    if invalid == "unified_stats_path":
        legacy = root / "meta/other_stats.json"
        legacy.write_text(stats)
        cfg.datasets.vla_data.unified_stats_path = str(legacy)
    if invalid:
        with pytest.raises(RTCError):
            validate_rtc_training_inputs(cfg)
    else:
        validate_rtc_training_inputs(cfg)


def test_ordinary_config_needs_no_rtc_setup():
    validate_rtc_training_inputs(OmegaConf.load(ROOT / "configs/train_humanoid.yaml"))


def test_companion_checks_resource_digests_and_required_index(tmp_path):
    from hashlib import sha256
    from posttrain.model.checkpoint_bundle import model_contract_sha256
    checkpoint = tmp_path / "step.pt"
    checkpoint.write_bytes(b"sample-weights")
    stats = tmp_path / "stats.json"
    stats.write_text('{"fixture": {}}')
    config = {"framework": {"qwenvl": {"base_vlm": "/models/Qwen3-VL-2B-Instruct", "vl_hidden_dim": 2048},
                            "action_model": {"action_dim": 40, "state_dim": 37, "future_action_window_size": 49,
                                             "rtc": {"enabled": True, "max_prefix_length": 10}}}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    contract = {"action_horizon": 50, "action_hz": 30, "external_action_dim": 38, "model_action_dim": 40,
                "state_dim": 37, "action_mode": "abs", "quat_order": "wxyz",
                "schema_id": "humanoid_abs38_v1", "state_gripper_semantics": "test-ordered-gripper"}
    manifest = {
        "schema_version": 1,
        "model_contract_sha256": model_contract_sha256(config, contract),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "normalization_sha256": sha256(stats.read_bytes()).hexdigest(),
        "resources": {"model_config": "config.json", "normalization": "stats.json"},
        "contract": contract, "provenance": {"training_run_id": "fixture", "training_source_identity": "fixture"},
        "training_rtc": {"enabled": True, "method": "prefix_conditioning_v1", "sampler_id": "trained_prefix_cond_v1",
                         "max_prefix_steps": 10, "supports_empty_prefix": True, "prefix_encoding": "local_root_q99_clip_v1"},
    }
    companion = tmp_path / "step.pt.rtc.json"
    companion.write_text(json.dumps(manifest))
    assert load_checkpoint_bundle(checkpoint).selected_mode == "trained"
    stats.write_text('{"other": {}}')
    with pytest.raises(RTCError, match="normalization_sha256"):
        load_checkpoint_bundle(checkpoint)
    companion.unlink()
    (tmp_path / "rtc_bundle_index.json").write_text(json.dumps({"checkpoints": {"step.pt": {}}}))
    with pytest.raises(RTCError, match="companion"):
        load_checkpoint_bundle(checkpoint)


@pytest.mark.parametrize("suffix", [".pt", ".safetensors"])
def test_trained_release_export_roundtrip_and_tamper_checks(tmp_path, monkeypatch, suffix):
    from scripts.export_checkpoint import main
    from posttrain.train.trainer_tools import read_checkpoint_file

    cfg = recipe(tmp_path, monkeypatch)
    cfg.datasets.vla_data.joint_no_clip = True
    run = Path(cfg.output_dir)
    run.mkdir()
    stats = run / "dataset_statistics.json"
    stats.write_text('{"robot": {}}')
    model = SimpleNamespace(action_model=SimpleNamespace(
        rtc=SimpleNamespace(enabled=True, max_prefix_length=10)))
    state = {"keep": torch.arange(10), "unused.w": torch.zeros(2)}
    checkpoint = run / "checkpoints" / ("sample" + suffix)
    save_training_checkpoint(state, checkpoint, config=cfg, model=model, normalization=stats)
    for index in (1, 2):
        dest = tmp_path / f"bundle-{index}"
        drop = ["--drop-prefix", "unused."] if index == 1 else []
        main(["--checkpoint", str(checkpoint), "--output", str(dest),
              "--set", "framework.qwenvl.base_vlm=/new/weights", *drop])
        checkpoint = dest / "checkpoints" / checkpoint.name
        bundle = load_checkpoint_bundle(checkpoint)
        assert bundle.selected_mode == "trained" and bundle.source == "checkpoint_manifest"
        assert bundle.training_rtc["prefix_encoding"] == "local_root_q99_joint_no_clip_v1"
        assert bundle.config["framework"]["qwenvl"]["model_type"] == "Qwen3-VL-2B-Instruct"
        assert bundle.config["framework"]["qwenvl"]["base_vlm"] == "/new/weights"
        assert "dataset_path" not in bundle.config["datasets"]["vla_data"]
        weights = read_checkpoint_file(checkpoint)
        assert set(weights) == {"keep"} and torch.equal(weights["keep"], state["keep"])
    with pytest.raises(RTCError, match="contract"):
        main(["--checkpoint", str(checkpoint), "--output", str(tmp_path / "unsafe"),
              "--set", "framework.action_model.rtc.max_prefix_length=9"])
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b"changed")
    with pytest.raises(RTCError, match="checkpoint_sha256"):
        load_checkpoint_bundle(checkpoint)
    checkpoint.write_bytes(original)
    checkpoint.with_name(checkpoint.name + ".rtc.json").unlink()
    with pytest.raises(RTCError, match="companion"):
        load_checkpoint_bundle(checkpoint)


def test_trained_export_schema_and_head_must_agree(tmp_path, monkeypatch):
    cfg = recipe(tmp_path, monkeypatch)
    run = Path(cfg.output_dir)
    run.mkdir()
    stats = run / "dataset_statistics.json"
    stats.write_text("{}")
    model = SimpleNamespace(action_model=SimpleNamespace(
        rtc=SimpleNamespace(enabled=True, max_prefix_length=9)))
    path = run / "final_model/model.pt"
    with pytest.raises(RTCError, match="disagree"):
        save_training_checkpoint({}, path, config=cfg, model=model, normalization=stats)
    cfg.rtc_contract.schema_id = "wrong"
    with pytest.raises(RTCError, match="contract"):
        validate_rtc_training_inputs(cfg)
    assert not path.exists()


def test_tiny_policy_training_to_strict_serving(tmp_path, monkeypatch, observation):
    """Use the real DiT, trainer save paths and loader with a small stand-in for the VLM."""
    from test_finalize_config import _import_train_module
    from posttrain.model import registry
    from posttrain.model.flow_matching_dit import DiTConfig
    from posttrain.model.policy import build_policy
    from posttrain.server.trained_rtc import load_policy

    class Backbone(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.model = SimpleNamespace(config=SimpleNamespace(hidden_size=8))

        def build_qwenvl_inputs(self, images, instructions):
            return {"attention_mask": torch.ones(len(images), 3, dtype=torch.bool)}

        def forward(self, attention_mask, **kwargs):
            return SimpleNamespace(hidden_states=[torch.ones(len(attention_mask), 3, 8)])

    torch.manual_seed(25)
    monkeypatch.setitem(registry.BACKBONES, "small", Backbone)
    monkeypatch.setitem(DiTConfig, "small", dict(input_embedding_dim=8, attention_head_dim=4, num_attention_heads=2))
    cfg = recipe(tmp_path, monkeypatch)
    cfg.framework.backbone_type = "small"
    action = cfg.framework.action_model
    action.update(dict(action_model_type="small", hidden_size=16, action_horizon=4, future_action_window_size=3,
                       num_inference_timesteps=2, num_target_vision_tokens=2))
    action.diffusion_model_cfg.update(dict(num_layers=2, output_dim=8, dropout=0.))
    action.rtc.max_prefix_length = 2
    cfg.datasets.vla_data.action_chunk_size = cfg.rtc_contract.action_horizon = 4
    cfg.trainer.repeated_diffusion_steps = 2
    run = Path(cfg.output_dir)
    (run / "checkpoints").mkdir(parents=True)
    stats = {"q01": [-1.] * 38, "q99": [1.] * 38}
    (run / "dataset_statistics.json").write_text(json.dumps({"robot": {"state": stats, "action": stats}}))
    tracked = wrap_config(cfg)
    model = build_policy(tracked)
    train = _import_train_module(monkeypatch)
    monkeypatch.setattr(train, "finish_wandb", lambda *args, **kwargs: None)
    accelerator = SimpleNamespace(num_processes=1, is_main_process=True, unwrap_model=lambda m: m,
                                  get_state_dict=lambda m: m.state_dict(), wait_for_everyone=lambda: None,
                                  print=lambda *args: None)
    trainer = train.VLATrainer(tracked, model, [], None, None, accelerator)
    trainer.checkpoint_dir = run / "checkpoints"
    batch = [{"image": [observation["image"]], "lang": "pick", "state": np.zeros((1, 37)),
              "action": np.zeros((4, 40)), "action_loss_mask": np.array([1, 1, 1, 0])}]
    losses = trainer.algorithm.compute_loss(model, batch)
    losses.total_loss.backward()
    metrics = trainer.algorithm.loss_metrics(losses)
    assert 0 <= metrics["debug/rtc_prefix_length_mean"] <= 2
    assert model.action_model.action_encoder.layer1.weight.grad is not None
    trainer._save_checkpoint()
    trainer._finalize_training()
    for path in (run / "checkpoints/steps_0_pytorch_model.pt", run / "final_model/pytorch_model.pt"):
        policy = load_policy(path, device="cpu", use_bf16=False, base_vlm="/local/moved", attn_implementation="sdpa")
        first = policy.infer(**observation)
        prefix = policy.make_prefix(first["actions"], 1, 2)
        result = policy.infer(**observation, prefix=prefix, delay=2)
        assert result["ready"] and np.isfinite(result["actions"]).all()
        np.testing.assert_array_equal(result["actions"][:2], prefix)


def test_explicit_ordinary_marker_and_conflicting_config(checkpoint):
    from posttrain.model.checkpoint_bundle import check_ordinary_checkpoint

    checkpoint.with_suffix(".rtc.json").write_text('{"training_rtc":{"enabled":false}}')
    check_ordinary_checkpoint(checkpoint)
    assert load_checkpoint_bundle(checkpoint).selected_mode == "inference"
    (checkpoint.parents[1] / "config.yaml").write_text("framework: {action_model: {rtc: {enabled: true}}}")
    with pytest.raises(RTCError, match="conflicts"):
        load_checkpoint_bundle(checkpoint)
