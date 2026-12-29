"""Build an inference policy from a run checkpoint.

A checkpoint is only a flat ``state_dict``; the model geometry (``config.yaml``)
and the de-normalization stats (``dataset_statistics.json``) are read from the
run directory two levels above the checkpoint::

    <run_dir>/
      config.yaml
      dataset_statistics.json
      checkpoints/<name>.pt

An optional ``inference_config.yaml`` next to ``config.yaml`` (or a path passed
explicitly) is merged on top, so a deployment can ship a sanitized,
inference-only config instead of the full training config.

The model itself is the repository policy (:func:`posttrain.model.policy.build_policy`),
loaded with the same strict checkpoint contract the trainer uses.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Callable, Optional, Sequence

from omegaconf import DictConfig, OmegaConf

from posttrain.model.checkpoint_bundle import (
    CheckpointBundle, RTCError, check_ordinary_checkpoint, check_ordinary_config, load_checkpoint_bundle,
)
from posttrain.model.config_compat import upgrade_legacy_keys
from posttrain.model.policy import build_policy
from posttrain.server.norm_stats import (
    discover_lora_adapter,
    load_norm_stats_for_run,
    merge_peft_lora_state_dict,
    read_dataset_statistics,
    read_lora_scaling,
    state_dict_has_lora,
)
from posttrain.train.trainer_tools import load_full_state_dict, read_checkpoint_file

logger = logging.getLogger(__name__)

# A model_loader builds a policy from a checkpoint path and returns an
# nn.Module-like object exposing ``norm_stats``, ``predict_action``, ``to``,
# ``eval`` and ``load_state_dict``. A loader may additionally accept a
# ``state_dict`` keyword to reuse an already-read checkpoint.
ModelLoader = Callable[..., object]

STATS_FILENAME = "dataset_statistics.json"
RUN_CONFIG_FILENAME = "config.yaml"
INFERENCE_CONFIG_FILENAME = "inference_config.yaml"


def _run_dir(checkpoint_path: Path) -> Path:
    return checkpoint_path.parents[1]


def load_run_config(
    checkpoint_path: str | Path,
    *,
    config_yaml: Optional[str] = None,
    inference_config: Optional[str] = None,
    base_vlm: Optional[str] = None,
    overrides: Optional[Sequence[str]] = None,
) -> DictConfig:
    """Load the model config for a checkpoint.

    ``overrides`` is an OmegaConf dotlist (``framework.qwenvl.max_pixels=200704``)
    applied last, so a deployment can retarget paths and image limits without
    editing the run config.
    """
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint `{checkpoint_path}` does not exist.")
    if ckpt.suffix not in {".pt", ".safetensors"}:
        raise ValueError(f"Unexpected checkpoint suffix: {ckpt.suffix}")

    run_dir = _run_dir(ckpt)
    config_path = Path(config_yaml) if config_yaml else run_dir / RUN_CONFIG_FILENAME
    if not config_path.exists():
        raise FileNotFoundError(f"Missing `{config_path.name}` for run dir `{run_dir}`.")

    cfg = upgrade_legacy_keys(OmegaConf.load(str(config_path)))
    check_ordinary_config(cfg)

    override_path = None
    if inference_config is not None:
        override_path = Path(inference_config)
        if not override_path.exists():
            raise FileNotFoundError(f"Missing inference config `{override_path}`.")
    elif (run_dir / INFERENCE_CONFIG_FILENAME).exists():
        override_path = run_dir / INFERENCE_CONFIG_FILENAME
    if override_path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(str(override_path)))

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    cfg = upgrade_legacy_keys(cfg)
    if base_vlm:
        OmegaConf.update(cfg, "framework.qwenvl.base_vlm", str(base_vlm), force_add=True)

    # Training-only reference to the checkpoint a run started from; inference
    # never reads it, so it is dropped rather than carried into the server.
    if OmegaConf.select(cfg, "trainer.pretrained_checkpoint") is not None:
        OmegaConf.update(cfg, "trainer.pretrained_checkpoint", None, force_add=True)

    check_ordinary_config(cfg)
    return cfg


def load_norm_stats(
    checkpoint_path: str | Path,
    *,
    stats_path: Optional[str] = None,
    required: bool = True,
) -> Optional[dict]:
    """Load normalization stats for action de-normalization.

    Uses ``stats_path`` if given, else ``<run_dir>/dataset_statistics.json``.
    With ``required=False`` a missing implicit file returns ``None``, letting the
    caller pass stats explicitly instead.
    """
    if stats_path is not None:
        return read_dataset_statistics(stats_path)
    path = _run_dir(Path(checkpoint_path)) / STATS_FILENAME
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing normalization stats file `{path}`.")
        logger.info("No %s next to the run; expecting explicit stats.", STATS_FILENAME)
        return None
    return read_dataset_statistics(path)


# Settings that select a kernel without changing weights or normalization.
BUNDLE_OVERRIDE_KEYS = frozenset({"framework.qwenvl.attn_implementation"})


def _override_keys(overrides: Optional[Sequence[str]]):
    return [str(item).split("=", 1)[0].strip() for item in overrides or ()]


def load_model(
    checkpoint_path: str,
    *,
    config_yaml: Optional[str] = None,
    inference_config: Optional[str] = None,
    base_vlm: Optional[str] = None,
    overrides: Optional[Sequence[str]] = None,
    stats_path: Optional[str] = None,
    state_dict: Optional[dict] = None,
    bundle: CheckpointBundle | None = None,
):
    """Reconstruct the policy and load checkpoint weights.

    Returns the policy on CPU with ``norm_stats`` attached when available; the
    caller moves it to a device and selects eval mode.
    """
    if bundle is None:
        check_ordinary_checkpoint(Path(checkpoint_path))
        cfg = load_run_config(
            checkpoint_path, config_yaml=config_yaml, inference_config=inference_config,
            base_vlm=base_vlm, overrides=overrides,
        )
    else:
        if Path(checkpoint_path).resolve() != bundle.checkpoint_path:
            raise RTCError("RTC_METADATA_CONFLICT", "Bundle belongs to a different checkpoint")
        if stats_path and Path(stats_path).resolve() != bundle.normalization_path.resolve():
            raise RTCError("RTC_METADATA_CONFLICT", "RTC statistics override conflicts with checkpoint bundle")
        if config_yaml and Path(config_yaml).resolve() != bundle.config_path.resolve():
            raise RTCError("RTC_METADATA_CONFLICT", "RTC config override conflicts with checkpoint bundle")
        if inference_config or not set(_override_keys(overrides)) <= BUNDLE_OVERRIDE_KEYS:
            raise RTCError(
                "RTC_METADATA_CONFLICT",
                "Use the verified RTC config; only --base_vlm and "
                + ", ".join(sorted(BUNDLE_OVERRIDE_KEYS)) + " may be overridden",
            )
        cfg = OmegaConf.create(bundle.config)
        if overrides:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
        if base_vlm:
            OmegaConf.update(cfg, "framework.qwenvl.base_vlm", str(base_vlm), force_add=True)
        if OmegaConf.select(cfg, "trainer.pretrained_checkpoint") is not None:
            cfg.trainer.pretrained_checkpoint = None
    model = build_policy(cfg)
    if state_dict is None:
        state_dict = read_checkpoint_file(checkpoint_path)
    load_full_state_dict(model, state_dict)
    model.norm_stats = bundle.norm_stats if bundle is not None else load_norm_stats(
        checkpoint_path, stats_path=stats_path, required=False
    )
    return model


def _call_loader(loader: ModelLoader, checkpoint_path: str, state_dict: Optional[dict] = None):
    """Call a model loader, reusing an already-read state dict when supported."""
    if state_dict is not None:
        try:
            accepts_state_dict = "state_dict" in inspect.signature(loader).parameters
        except (TypeError, ValueError):  # builtins / C callables
            accepts_state_dict = False
        if accepts_state_dict:
            return loader(checkpoint_path, state_dict=state_dict)
    return loader(checkpoint_path)


def load_vla_model(
    ckpt_path: str | Path,
    *,
    base_ckpt: str | None = None,
    lora_adapter: str | None = None,
    force_lora: bool = False,
    model_loader: ModelLoader | None = None,
    rtc: bool = False,
    expected_rtc_mode: str | None = None,
    stats_path: str | None = None,
):
    """Load a plain full checkpoint or a PEFT-LoRA checkpoint (merged).

    Args:
        ckpt_path: Path to the ``.pt`` / ``.safetensors`` checkpoint.
        base_ckpt: Base full checkpoint for a LoRA run (default: run config).
        lora_adapter: Optional PEFT adapter dir (auto-discovers sibling adapter).
        force_lora: Force the LoRA merge path even if no peft keys are detected.
        expected_rtc_mode: Optional sampler required by the caller before loading weights.
        model_loader: Builder used to construct the policy; defaults to
            :func:`load_model`.

    Returns:
        (model, used_lora): the built model and whether the LoRA path was taken.
    """
    loader: ModelLoader = model_loader or load_model
    ckpt_path = Path(ckpt_path)
    bundle = None
    if not rtc:
        check_ordinary_checkpoint(ckpt_path)
    elif not (force_lora or lora_adapter):
        # Only an unmarked adapter can inherit normalization from its base run.
        # Check every declaration before reading a potentially large archive.
        if ((ckpt_path.parent.parent / STATS_FILENAME).exists()
                or ckpt_path.with_name(ckpt_path.name + ".rtc.json").exists()
                or ckpt_path.with_suffix(".rtc.json").exists()):
            bundle = load_checkpoint_bundle(ckpt_path)
            if expected_rtc_mode and bundle.selected_mode != expected_rtc_mode:
                raise RTCError("RTC_MODE_MISMATCH", f"This loader requires {expected_rtc_mode} RTC weights")
        else:
            check_ordinary_checkpoint(ckpt_path)
    state_dict = read_checkpoint_file(ckpt_path)
    is_lora = force_lora or bool(lora_adapter) or state_dict_has_lora(state_dict)

    def load_rtc_model(bundle, weights=None):
        if "bundle" not in inspect.signature(loader).parameters:
            raise RTCError("RTC_BACKEND_UNAVAILABLE", "RTC model_loader must accept the verified bundle")
        model = loader(str(bundle.checkpoint_path), state_dict=weights, bundle=bundle)
        model.checkpoint_bundle = bundle
        model.norm_stats = bundle.norm_stats
        return model

    if not is_lora:
        if rtc:
            bundle = bundle or load_checkpoint_bundle(ckpt_path)
            if stats_path and Path(stats_path).resolve() != bundle.normalization_path.resolve():
                raise RTCError("RTC_METADATA_CONFLICT", "RTC normalization override conflicts with checkpoint bundle")
            return load_rtc_model(bundle, state_dict), False
        logger.info("Loading full checkpoint: %s", ckpt_path)
        return _call_loader(loader, str(ckpt_path), state_dict), False

    if expected_rtc_mode == "trained" or (bundle and bundle.selected_mode == "trained"):
        raise RTCError("RTC_BACKEND_UNAVAILABLE", "Trained RTC does not support LoRA merging")
    adapter_dir = Path(lora_adapter) if lora_adapter else discover_lora_adapter(ckpt_path)
    run_cfg = ckpt_path.parent.parent / RUN_CONFIG_FILENAME
    rank, alpha = read_lora_scaling(adapter_dir, run_cfg if run_cfg.exists() else None)
    base = base_ckpt
    if base is None and run_cfg.exists():
        base = OmegaConf.select(OmegaConf.load(run_cfg), "trainer.pretrained_checkpoint")
    if not base:
        raise ValueError(
            "A LoRA checkpoint needs the full base checkpoint it was trained on. "
            "Pass `base_ckpt` (--base_ckpt) explicitly."
        )
    logger.info(
        "LoRA checkpoint detected. base=%s adapter=%s r=%d alpha=%d",
        base,
        adapter_dir,
        rank,
        alpha,
    )
    check_ordinary_checkpoint(Path(base))
    if rtc:
        adapter_bundle = load_checkpoint_bundle(
            ckpt_path, is_lora=True,
            legacy_normalization_path=Path(base).parent.parent / STATS_FILENAME,
        )
        if stats_path and Path(stats_path).resolve() != adapter_bundle.normalization_path.resolve():
            raise RTCError("RTC_METADATA_CONFLICT", "RTC normalization override conflicts with checkpoint bundle")
        base_bundle = load_checkpoint_bundle(base)
        model = load_rtc_model(base_bundle)
    else:
        model = _call_loader(loader, str(base))
    merged = merge_peft_lora_state_dict(state_dict, rank=rank, lora_alpha=alpha)
    incompatible = model.load_state_dict(merged, strict=False)
    logger.info(
        "Loaded merged LoRA weights (missing=%d unexpected=%d)",
        len(incompatible.missing_keys),
        len(incompatible.unexpected_keys),
    )
    if rtc:
        model.checkpoint_bundle = adapter_bundle
        model.norm_stats = adapter_bundle.norm_stats
    else:
        load_norm_stats_for_run(ckpt_path, model, base_ckpt=str(base))
    return model, True
