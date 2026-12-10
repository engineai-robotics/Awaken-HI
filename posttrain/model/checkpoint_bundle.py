"""Read ordinary checkpoint metadata before constructing or deserializing a model."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from posttrain.model.config_compat import upgrade_legacy_keys


class RTCError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


_UNSUPPORTED = "Training-time RTC checkpoints are not supported"


def check_ordinary_config(config: DictConfig) -> None:
    if OmegaConf.select(config, "framework.action_model.rtc.enabled") is True:
        raise RTCError("RTC_MODE_MISMATCH", _UNSUPPORTED)


def check_ordinary_checkpoint(checkpoint: Path) -> None:
    """Check on-disk declarations even when the caller overrides the config."""
    for companion in (checkpoint.with_name(checkpoint.name + ".rtc.json"), checkpoint.with_suffix(".rtc.json")):
        if companion.exists():
            try:
                declaration = json.loads(companion.read_text())["training_rtc"]
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise RTCError("RTC_MODE_MISMATCH", _UNSUPPORTED) from exc
            if (not isinstance(declaration, dict) or set(declaration) != {"enabled"}
                    or declaration["enabled"] is not False):
                raise RTCError("RTC_MODE_MISMATCH", _UNSUPPORTED)
    config_path = checkpoint.parent.parent / "config.yaml"
    if config_path.is_file():
        check_ordinary_config(OmegaConf.load(config_path))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pin_vlm_architecture(config):
    """Preserve the recorded backbone name when its weights are relocated."""
    qwenvl = config.get("framework", {}).get("qwenvl", {})
    if "base_vlm" in qwenvl:
        qwenvl.setdefault("model_type", Path(str(qwenvl["base_vlm"])).name)


@dataclass
class CheckpointBundle:
    checkpoint_path: Path
    config_path: Path
    normalization_path: Path
    config: dict
    norm_stats: dict
    checkpoint_id: str
    selected_mode = "inference"

    @property
    def contract(self):
        return self.config.get("rtc_contract") or {}


def load_checkpoint_bundle(checkpoint, *, config_path=None, normalization_path=None,
                           is_lora=False, legacy_normalization_path=None):
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file() or checkpoint.suffix not in {".pt", ".pth", ".safetensors"}:
        raise RTCError("RTC_METADATA_INVALID", f"Unsupported or missing checkpoint: {checkpoint}")
    check_ordinary_checkpoint(checkpoint)
    run_dir = checkpoint.parent.parent
    cfg_path = Path(config_path) if config_path else run_dir / "config.yaml"
    stats_path = Path(normalization_path) if normalization_path else run_dir / "dataset_statistics.json"
    if is_lora and normalization_path is None and not stats_path.exists() and legacy_normalization_path:
        stats_path = Path(legacy_normalization_path)
    try:
        cfg = OmegaConf.load(cfg_path)
        check_ordinary_config(cfg)
        config = upgrade_legacy_keys(OmegaConf.to_container(cfg, resolve=True))
        stats = json.loads(stats_path.read_text())
    except RTCError:
        raise
    except (OSError, ValueError) as exc:
        raise RTCError("RTC_METADATA_INCOMPLETE", f"Cannot read checkpoint resources: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(stats, dict):
        raise RTCError("RTC_METADATA_INVALID", "Config and normalization statistics must be objects")
    pin_vlm_architecture(config)
    return CheckpointBundle(checkpoint, cfg_path, stats_path, config, stats, "sha256:" + sha256_file(checkpoint))
