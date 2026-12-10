"""Legacy config keys, loader overrides, preflight backbone ids, shared transforms."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from posttrain.model.checkpoint_bundle import RTCError, load_checkpoint_bundle
from posttrain.model.config_compat import RENAMED_ACTION_MODEL_KEYS, upgrade_legacy_keys
from posttrain.server import model_loading

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import preflight  # noqa: E402

(LEGACY_KEY, NEW_KEY), = RENAMED_ACTION_MODEL_KEYS.items()


@pytest.mark.parametrize("wrap", [dict, OmegaConf.create])
def test_legacy_stability_flag_is_renamed(wrap):
    cfg = upgrade_legacy_keys(wrap({"framework": {"action_model": {LEGACY_KEY: True, "action_dim": 40}}}))
    action_model = cfg["framework"]["action_model"]
    assert LEGACY_KEY not in action_model
    assert action_model[NEW_KEY] is True
    assert action_model["action_dim"] == 40


def test_legacy_stability_flag_conflict_and_noop():
    with pytest.raises(ValueError, match="conflicts"):
        upgrade_legacy_keys({"framework": {"action_model": {LEGACY_KEY: True, NEW_KEY: False}}})
    same = {"framework": {"action_model": {LEGACY_KEY: True, NEW_KEY: True}}}
    assert upgrade_legacy_keys(same)["framework"]["action_model"] == {NEW_KEY: True}
    for cfg in ({}, {"framework": {}}, {"framework": {"action_model": {NEW_KEY: False}}}):
        assert upgrade_legacy_keys(cfg) == cfg


def _legacy_run(checkpoint):
    (checkpoint.parent.parent / "config.yaml").write_text(
        f"framework:\n  qwenvl:\n    attn_implementation: flash_attention_2\n"
        f"  action_model:\n    {LEGACY_KEY}: true\n"
    )
    return checkpoint


def test_run_config_and_bundle_read_legacy_flag(checkpoint):
    _legacy_run(checkpoint)
    cfg = model_loading.load_run_config(str(checkpoint))
    assert cfg.framework.action_model[NEW_KEY] is True
    assert LEGACY_KEY not in cfg.framework.action_model
    bundle = load_checkpoint_bundle(checkpoint)
    assert bundle.config["framework"]["action_model"] == {NEW_KEY: True}


def test_bundle_mode_allows_only_attention_override(checkpoint, monkeypatch):
    _legacy_run(checkpoint)
    bundle = load_checkpoint_bundle(checkpoint)
    built = []

    class Stop(Exception):
        pass

    def fake_build(cfg):
        built.append(cfg)
        raise Stop

    monkeypatch.setattr(model_loading, "build_policy", fake_build)
    with pytest.raises(Stop):
        model_loading.load_model(
            str(checkpoint), bundle=bundle, overrides=["framework.qwenvl.attn_implementation=sdpa"]
        )
    assert built[-1].framework.qwenvl.attn_implementation == "sdpa"
    assert built[-1].framework.action_model[NEW_KEY] is True
    assert bundle.config["framework"]["qwenvl"]["attn_implementation"] == "flash_attention_2"

    with pytest.raises(RTCError, match="attn_implementation"):
        model_loading.load_model(str(checkpoint), bundle=bundle, overrides=["framework.qwenvl.max_pixels=1"])
    with pytest.raises(RTCError):
        model_loading.load_model(str(checkpoint), bundle=bundle, inference_config="x.yaml")


@pytest.mark.parametrize("module_name", ["posttrain.server.sync_infer", "posttrain.server.inference_rtc"])
def test_load_policy_attn_implementation_binds_override(monkeypatch, module_name):
    import importlib

    module = importlib.import_module(module_name)
    captured = {}

    class FakeHumanoidPolicy:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop")

    monkeypatch.setattr(module, "HumanoidPolicy", FakeHumanoidPolicy)
    with pytest.raises(RuntimeError, match="stop"):
        module.load_policy("ckpt.pt", device="cpu", attn_implementation="sdpa")
    assert captured["model_loader"].keywords == {
        "overrides": ["framework.qwenvl.attn_implementation=sdpa"]
    }


def test_preflight_accepts_hf_repo_id(tmp_path, capsys):
    preflight.check_backbone("Qwen/Qwen3-VL-2B-Instruct")
    assert "Hugging Face repo id" in capsys.readouterr().out
    assert not preflight.is_hf_repo_id("/abs/Qwen3-VL")
    assert not preflight.is_hf_repo_id("./Qwen/Qwen3-VL")
    assert not preflight.is_hf_repo_id("a/b/c")
    local = tmp_path / "org" / "name"
    local.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="config.json"):
        preflight.check_backbone(str(local))


def test_server_transforms_share_training_math():
    from posttrain.data.transform import root_frame
    from posttrain.server import transforms

    for name in transforms.__all__:
        assert getattr(transforms, name) is getattr(root_frame, name)
