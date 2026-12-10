"""Normalization-stats loading and LoRA-merge checkpoint utilities.

These helpers cover:

* loading a run's ``dataset_statistics.json`` normalization stats,
* resolving the un-normalization key,
* detecting and merging a PEFT-LoRA DiT checkpoint into a plain state dict.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

PEFT_DIT_PREFIX = "action_model.model.base_model.model."
PLAIN_DIT_PREFIX = "action_model.model."

# 29 whole-body joint names in the model's dof ordering.
DOF_JOINT_NAMES = (
    "J00_HIP_PITCH_L",
    "J01_HIP_ROLL_L",
    "J02_HIP_YAW_L",
    "J03_KNEE_PITCH_L",
    "J04_ANKLE_PITCH_L",
    "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R",
    "J07_HIP_ROLL_R",
    "J08_HIP_YAW_R",
    "J09_KNEE_PITCH_R",
    "J10_ANKLE_PITCH_R",
    "J11_ANKLE_ROLL_R",
    "J12_TORSO_YAW",
    "J13_SHOULDER_PITCH_L",
    "J14_SHOULDER_ROLL_L",
    "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L",
    "J17_ELBOW_YAW_L",
    "J18_WRIST_PITCH_L",
    "J19_WRIST_ROLL_L",
    "J20_SHOULDER_PITCH_R",
    "J21_SHOULDER_ROLL_R",
    "J22_SHOULDER_YAW_R",
    "J23_ELBOW_PITCH_R",
    "J24_ELBOW_YAW_R",
    "J25_WRIST_PITCH_R",
    "J26_WRIST_ROLL_R",
    "J27_HEAD_PITCH",
    "J28_HEAD_YAW",
)


def read_dataset_statistics(stats_path: str | Path) -> dict:
    """Load a ``dataset_statistics.json`` into a norm-stats dict.

    The returned structure is the one attached to ``model.norm_stats``::

        {"<key>": {"state": {"q01": [...], "q99": [...]},
                    "action": {"q01": [...], "q99": [...]}, ...}, ...}
    """
    stats_path = Path(stats_path)
    if not stats_path.exists():
        raise FileNotFoundError(f"dataset_statistics.json not found: {stats_path}")
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    if not isinstance(stats, dict) or not stats:
        raise ValueError(f"invalid/empty dataset statistics in {stats_path}")
    return stats


def check_unnorm_key(norm_stats: dict, unnorm_key: str | None) -> str:
    """Infer or validate the dataset stats key used for un-normalization."""
    if unnorm_key is None:
        assert len(norm_stats) == 1, (
            "Your model was trained on more than one dataset, please pass an "
            "`unnorm_key` from the following options to choose the statistics "
            f"used for un-normalizing actions: {norm_stats.keys()}"
        )
        unnorm_key = next(iter(norm_stats.keys()))

    assert unnorm_key in norm_stats, (
        "The `unnorm_key` you chose is not in the set of available dataset "
        f"statistics, please choose from: {norm_stats.keys()}"
    )
    return unnorm_key


def state_dict_has_lora(state_dict: dict) -> bool:
    return any(
        ("lora_" in key) or (".lora_A." in key) or (".lora_B." in key) for key in state_dict
    )


def read_lora_scaling(adapter_dir: Path | None, run_config: Path | None) -> tuple[int, int]:
    """Return (r, lora_alpha) from adapter_config.json or run config.yaml."""
    if adapter_dir is not None:
        cfg_path = adapter_dir / "adapter_config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            return int(cfg.get("r", 16)), int(cfg.get("lora_alpha", 32))
    if run_config is not None and run_config.exists():
        try:
            from omegaconf import OmegaConf

            cfg = OmegaConf.load(run_config)
            lora_cfg = OmegaConf.select(cfg, "trainer.lora") or {}
            return int(lora_cfg.get("r", 16)), int(lora_cfg.get("lora_alpha", 32))
        except Exception as exc:
            logger.warning("Failed to read LoRA rank/alpha from %s: %s", run_config, exc)
    return 16, 32


def discover_lora_adapter(ckpt_path: Path) -> Path | None:
    """Map steps_N_pytorch_model.pt -> steps_N_lora_adapter/ when present."""
    stem = ckpt_path.name
    if not stem.endswith("_pytorch_model.pt"):
        return None
    adapter = ckpt_path.with_name(stem.replace("_pytorch_model.pt", "_lora_adapter"))
    return adapter if adapter.is_dir() else None


def merge_peft_lora_state_dict(
    state_dict: dict,
    *,
    rank: int,
    lora_alpha: int,
) -> dict[str, torch.Tensor]:
    """Flatten a PEFT-wrapped DiT state dict into a plain policy checkpoint.

    Converts:
      action_model.model.base_model.model.X.base_layer.weight (+ LoRA A/B)
        -> action_model.model.X.weight  (with LoRA merged)
      action_model.model.base_model.model.Y
        -> action_model.model.Y
    """
    scale = float(lora_alpha) / float(rank)
    merged: dict[str, torch.Tensor] = {}
    lora_modules: set[str] = set()

    for key in state_dict:
        if key.endswith(".lora_A.default.weight"):
            lora_modules.add(key[: -len(".lora_A.default.weight")])

    for module_prefix in sorted(lora_modules):
        weight_key = f"{module_prefix}.base_layer.weight"
        a_key = f"{module_prefix}.lora_A.default.weight"
        b_key = f"{module_prefix}.lora_B.default.weight"
        if weight_key not in state_dict or a_key not in state_dict or b_key not in state_dict:
            raise KeyError(f"Incomplete LoRA triple for `{module_prefix}`")
        base_w = state_dict[weight_key].to(dtype=torch.float32)
        lora_a = state_dict[a_key].to(dtype=torch.float32)
        lora_b = state_dict[b_key].to(dtype=torch.float32)
        # PEFT Linear: delta = B @ A, shapes (out,r) @ (r,in) -> (out,in)
        delta = (lora_b @ lora_a) * scale
        out_key = module_prefix.replace(PEFT_DIT_PREFIX, PLAIN_DIT_PREFIX, 1) + ".weight"
        merged[out_key] = (base_w + delta).to(dtype=state_dict[weight_key].dtype)

        bias_key = f"{module_prefix}.base_layer.bias"
        if bias_key in state_dict:
            out_bias = module_prefix.replace(PEFT_DIT_PREFIX, PLAIN_DIT_PREFIX, 1) + ".bias"
            merged[out_bias] = state_dict[bias_key]

    skip_suffixes = (
        ".lora_A.default.weight",
        ".lora_B.default.weight",
        ".base_layer.weight",
        ".base_layer.bias",
    )
    for key, value in state_dict.items():
        if any(key.endswith(suf) for suf in skip_suffixes):
            continue
        if key.startswith(PEFT_DIT_PREFIX):
            out_key = PLAIN_DIT_PREFIX + key[len(PEFT_DIT_PREFIX) :]
        else:
            out_key = key
        if out_key in merged:
            continue
        merged[out_key] = value

    logger.info(
        "Merged LoRA into plain state dict: modules=%d keys=%d->%d (r=%d alpha=%d scale=%.4f)",
        len(lora_modules),
        len(state_dict),
        len(merged),
        rank,
        lora_alpha,
        scale,
    )
    return merged


def load_norm_stats_for_run(ckpt_path: Path, model, base_ckpt: str | None = None) -> None:
    """Attach ``dataset_statistics.json`` to ``model.norm_stats`` (LoRA path)."""
    stats_path = ckpt_path.parent.parent / "dataset_statistics.json"
    if not stats_path.exists() and base_ckpt:
        stats_path = Path(base_ckpt).parent.parent / "dataset_statistics.json"
    if not stats_path.exists():
        raise FileNotFoundError(
            f"dataset_statistics.json not found near {ckpt_path} "
            "(needed after LoRA merge load)"
        )
    model.norm_stats = read_dataset_statistics(stats_path)
    logger.info("Loaded norm stats from %s", stats_path)
