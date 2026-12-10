"""Resolve identical episode split settings for cache prewarm and training."""
from __future__ import annotations

import argparse

from omegaconf import OmegaConf


def normalize_episode_split_policy(value):
    """Map CLI/YAML null spellings to None before computing cache keys."""
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in ("", "null", "none", "~"):
        return None
    if value not in ("stride", "last_episode_per_dataset"):
        raise ValueError(f"Unsupported episode_split_policy: {value!r}")
    return value


def resolve_split_settings(config_path, overrides, *, prewarm_val_stride=None):
    """Use final CLI > legacy stride environment > YAML > launcher defaults.

    PREWARM_VAL_STRIDE historically changed only prewarming, making its caches
    inconsistent with training. Treat an explicit value as a shared override;
    a trailing training CLI override remains authoritative for both phases.
    """
    cfg = OmegaConf.load(config_path)
    data = OmegaConf.to_container(cfg.datasets.vla_data, resolve=True)
    settings = {
        "episode_split_policy": data.get("episode_split_policy", "stride"),
        "val_stride": data.get("val_stride", 1000),
    }
    if prewarm_val_stride not in (None, ""):
        settings["val_stride"] = prewarm_val_stride
    prefix = "datasets.vla_data."
    index = 0
    while index < len(overrides):
        option, equal, value = overrides[index].lstrip("-").partition("=")
        name = option.removeprefix(prefix)
        if option.startswith(prefix) and name in settings:
            if not equal:
                index += 1
                if index == len(overrides) or overrides[index].startswith("--"):
                    raise ValueError(f"{option} requires a value")
                value = overrides[index]
            settings[name] = OmegaConf.from_dotlist([f"value={value}"]).value
        index += 1
    settings["episode_split_policy"] = normalize_episode_split_policy(settings["episode_split_policy"])
    stride = settings["val_stride"]
    try:
        if isinstance(stride, bool) or str(int(stride)) != str(stride).strip():
            raise ValueError
        stride = int(stride)
        if stride <= 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"val_stride must be a positive integer, got {stride!r}") from None
    settings["val_stride"] = stride
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--prewarm-val-stride", default=None)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    result = resolve_split_settings(args.config, args.overrides, prewarm_val_stride=args.prewarm_val_stride)
    print(result["episode_split_policy"] or "null")
    print(result["val_stride"])


if __name__ == "__main__":
    main()
