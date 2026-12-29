"""Run directory isolation and final checkpoint configuration."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from posttrain.model.checkpoint_bundle import load_checkpoint_bundle
from posttrain.server.model_loading import load_run_config
from posttrain.train.config_tracker import wrap_config


def _import_train_module(monkeypatch):
    """Import posttrain.train.train without a distributed or DeepSpeed runtime."""
    monkeypatch.delitem(sys.modules, "posttrain.train.train", raising=False)

    class _DummyAccelerator:
        def __init__(self, *args, **kwargs):
            self.state = "stub"

        def print(self, *args, **kwargs):
            pass

    fake_accelerate = types.ModuleType("accelerate")
    fake_accelerate.Accelerator = _DummyAccelerator
    monkeypatch.setitem(sys.modules, "accelerate", fake_accelerate)

    fake_logging = types.ModuleType("accelerate.logging")
    fake_logging.get_logger = lambda name=None: SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "accelerate.logging", fake_logging)

    fake_utils = types.ModuleType("accelerate.utils")
    fake_utils.set_seed = lambda *a, **k: None
    fake_utils.DistributedType = SimpleNamespace(DEEPSPEED="DEEPSPEED", NO="NO")
    monkeypatch.setitem(sys.modules, "accelerate.utils", fake_utils)

    module = importlib.import_module("posttrain.train.train")
    monkeypatch.delitem(sys.modules, "posttrain.train.train", raising=False)
    return module


def _make_trainer(train_module, output_dir: Path, *, save_format: str = "pt", is_main: bool = True):
    raw_cfg = OmegaConf.create(
        {
            "run_id": output_dir.name,
            "run_root_dir": str(output_dir.parent),
            "output_dir": str(output_dir),
            "framework": {
                "qwenvl": {"base_vlm": "/fake/Qwen3-VL-2B-Instruct", "max_pixels": None, "min_pixels": None},
                "action_model": {"action_dim": 40, "state_dim": 37, "action_horizon": 50},
            },
            "datasets": {
                "vla_data": {
                    "robot_type": "humanoid_local_root",
                    "action_mode": "abs",
                    "include_state": True,
                    "image_size": [224, 224],
                    "sampling_repeat_rules": [],
                }
            },
            "trainer": {
                "max_train_steps": 30000,
                "save_interval": 30001,
                "save_format": save_format,
            },
        }
    )
    tracked = wrap_config(raw_cfg)
    # Simulate normal training access to model/data/trainer fields (no _save_checkpoint call).
    _ = tracked.framework.qwenvl.base_vlm
    _ = tracked.framework.action_model.action_dim
    _ = tracked.datasets.vla_data.robot_type
    _ = tracked.trainer.max_train_steps

    waited = []
    trainer = train_module.VLATrainer.__new__(train_module.VLATrainer)
    trainer.config = tracked
    trainer.model = torch.nn.Linear(2, 2)
    trainer.completed_steps = 30000
    trainer.tb_writer = None
    trainer.accelerator = SimpleNamespace(
        is_main_process=is_main,
        get_state_dict=lambda m: m.state_dict(),
        wait_for_everyone=lambda: waited.append(True),
        print=lambda *a, **k: None,
    )
    return trainer, waited


def _write_dummy_stats(output_dir: Path) -> None:
    stats = {"q01": [-1.0] * 38, "q99": [1.0] * 38}
    (output_dir / "dataset_statistics.json").write_text(
        json.dumps({"robot": {"action": stats, "state": stats}}), encoding="utf-8"
    )


def test_preload_modules_are_imported_before_training(tmp_path, monkeypatch):
    (tmp_path / "site_patch_a.py").write_text("import builtins\nbuiltins._site_patch_order = ['a']\n")
    (tmp_path / "site_patch_b.py").write_text("import builtins\nbuiltins._site_patch_order.append('b')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("site_patch_a", "site_patch_b"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("POSTTRAIN_PRELOAD_MODULES", " site_patch_a, ,site_patch_b ")
    import builtins

    try:
        _import_train_module(monkeypatch)
        assert builtins._site_patch_order == ["a", "b"]
    finally:
        if hasattr(builtins, "_site_patch_order"):
            del builtins._site_patch_order


def test_finalize_training_saves_config_yaml_for_pt(tmp_path, monkeypatch):
    train_module = _import_train_module(monkeypatch)
    monkeypatch.setattr(train_module, "finish_wandb", lambda *a, **k: None)

    run_dir = tmp_path / "run_end_only"
    run_dir.mkdir(parents=True)
    _write_dummy_stats(run_dir)

    trainer, waited = _make_trainer(train_module, run_dir, save_format="pt")
    trainer._finalize_training()

    final_ckpt = run_dir / "final_model" / "pytorch_model.pt"
    config_path = run_dir / "config.yaml"
    state_path = run_dir / "final_model" / "trainer_state.json"

    assert final_ckpt.is_file()
    assert config_path.is_file()
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"global_step": 30000}
    assert waited == [True]

    loaded_cfg = load_run_config(final_ckpt)
    assert loaded_cfg.framework.action_model.action_dim == 40
    assert loaded_cfg.framework.action_model.action_horizon == 50
    assert loaded_cfg.datasets.vla_data.include_state is True
    assert list(loaded_cfg.datasets.vla_data.image_size) == [224, 224]

    bundle = load_checkpoint_bundle(final_ckpt)
    assert bundle.config_path == config_path.resolve()


def test_finalize_training_saves_config_yaml_for_safetensors(tmp_path, monkeypatch):
    train_module = _import_train_module(monkeypatch)
    monkeypatch.setattr(train_module, "finish_wandb", lambda *a, **k: None)

    run_dir = tmp_path / "run_safetensors"
    run_dir.mkdir(parents=True)
    _write_dummy_stats(run_dir)

    trainer, _ = _make_trainer(train_module, run_dir, save_format="safetensors")
    trainer._finalize_training()

    final_ckpt = run_dir / "final_model" / "model.safetensors"
    assert final_ckpt.is_file()
    assert (run_dir / "config.yaml").is_file()
    assert load_run_config(final_ckpt).framework.action_model.action_dim == 40


def test_finalize_training_non_main_process_skips_writes(tmp_path, monkeypatch):
    train_module = _import_train_module(monkeypatch)
    monkeypatch.setattr(train_module, "finish_wandb", lambda *a, **k: None)

    run_dir = tmp_path / "run_rank1"
    run_dir.mkdir(parents=True)

    trainer, waited = _make_trainer(train_module, run_dir, is_main=False)
    trainer._finalize_training()

    assert not (run_dir / "final_model").exists()
    assert not (run_dir / "config.yaml").exists()
    assert waited == [True]


def _run_config(root, rtc):
    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = OmegaConf.load(configs / "train_humanoid.yaml")
    if rtc:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(configs / "rtc_humanoid.yaml"))
    cfg.run_root_dir = str(root)
    return cfg


@pytest.mark.parametrize("rtc", [False, True])
@pytest.mark.parametrize("resume", [False, True])
def test_run_directory_rejects_mixed_training_modes(tmp_path, monkeypatch, rtc, resume):
    train = _import_train_module(monkeypatch)
    original = _run_config(tmp_path, not rtc)
    cfg = _run_config(tmp_path, rtc)
    assert cfg.run_id != original.run_id
    run = train.setup_directories(wrap_config(original))
    OmegaConf.save(original, run / "config.yaml")
    _write_dummy_stats(run)
    cfg.run_id = original.run_id
    cfg.trainer.is_resume = resume
    with pytest.raises(ValueError, match="cannot share"):
        train.setup_directories(wrap_config(cfg))


@pytest.mark.parametrize("filename", ["steps_2_pytorch_model.pt", "steps_2_model.safetensors"])
def test_rtc_resume_requires_matching_interrupted_run(tmp_path, monkeypatch, filename):
    train = _import_train_module(monkeypatch)
    cfg = _run_config(tmp_path, True)
    cfg.run_id = "original-run"
    cfg.trainer.is_resume = True
    with pytest.raises(ValueError, match="No RTC run"):
        train.setup_directories(wrap_config(cfg))
    cfg.trainer.is_resume = False
    run = train.setup_directories(wrap_config(cfg))
    OmegaConf.save(cfg, run / "config.yaml")
    with pytest.raises(ValueError, match="Existing RTC run"):
        train.setup_directories(wrap_config(cfg))
    cfg.trainer.is_resume = True
    with pytest.raises(ValueError, match="No RTC checkpoint"):
        train.setup_directories(wrap_config(cfg))
    (run / "checkpoints" / filename).touch()
    assert train.setup_directories(wrap_config(cfg)) == run
    cfg.framework.action_model.rtc.max_prefix_length = 5
    with pytest.raises(ValueError, match="max_prefix_length"):
        train.setup_directories(wrap_config(cfg))
    cfg.framework.action_model.rtc.max_prefix_length = 10
    (run / "final_model").mkdir()
    (run / "final_model" / "trainer_state.json").write_text("{}")
    with pytest.raises(ValueError, match="Completed RTC run"):
        train.setup_directories(wrap_config(cfg))
