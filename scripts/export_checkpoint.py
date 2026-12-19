#!/usr/bin/env python
"""Export a trained run into a minimal inference/post-training bundle.

Writes ``<output>/config.yaml``, ``<output>/dataset_statistics.json`` and
``<output>/checkpoints/<checkpoint name>``. Tensors whose names start with any
``--drop-prefix`` are removed; every other tensor is written unchanged. The
config keeps only the keys that model construction, normalization and the
inference server read. The source files are only read.

    python scripts/export_checkpoint.py \\
        --checkpoint /path/to/run/checkpoints/steps_N_pytorch_model.pt \\
        --output /path/to/policy_bundle \\
        --drop-prefix unused_head. \\
        --set framework.qwenvl.base_vlm=Qwen/Qwen3-VL-2B-Instruct
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch
from omegaconf import OmegaConf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from posttrain.model.config_compat import upgrade_legacy_keys  # noqa: E402

FRAMEWORK_KEYS = ("policy_type", "backbone_type", "action_head_type", "qwenvl", "action_model")
VLA_DATA_KEYS = (
    "action_chunk_size",
    "action_mode",
    "dataset_py",
    "image_size",
    "include_state",
    "joint_no_clip",
    "robot_type",
    "stats_profile",
    "use_unified_stats",
    "video_backend",
)
TRAINER_KEYS = ("repeated_diffusion_steps",)
TOP_LEVEL_KEYS = ("seed",)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _subset(mapping: dict, keys) -> dict:
    return {key: mapping[key] for key in keys if key in mapping}


def export_config(source: dict, overrides) -> dict:
    """Keep the inference-relevant subset of a run config, then apply overrides."""
    source = upgrade_legacy_keys(copy.deepcopy(source))
    framework = source.get("framework", {})
    vla_data = source.get("datasets", {}).get("vla_data", {})
    trainer = source.get("trainer", {})
    out = _subset(source, TOP_LEVEL_KEYS)
    out["framework"] = _subset(framework, FRAMEWORK_KEYS)
    out["datasets"] = {"vla_data": _subset(vla_data, VLA_DATA_KEYS)}
    out["trainer"] = _subset(trainer, TRAINER_KEYS)
    cfg = OmegaConf.create(out)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_container(cfg, resolve=True)


def filter_state_dict(state_dict, drop_prefixes):
    kept, dropped = OrderedDict(), []
    for key, value in state_dict.items():
        if any(key.startswith(prefix) for prefix in drop_prefixes):
            dropped.append(key)
        else:
            kept[key] = value
    return kept, dropped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None, help="Defaults to <run>/config.yaml.")
    parser.add_argument("--stats", type=Path, default=None, help="Defaults to <run>/dataset_statistics.json.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drop-prefix", action="append", default=[], help="Tensor name prefix to drop; repeatable.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Config override; repeatable.")
    parser.add_argument("--force", action="store_true", help="Replace an existing output directory.")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint.resolve()
    run_dir = checkpoint.parent.parent
    config_path = (args.config or run_dir / "config.yaml").resolve()
    stats_path = (args.stats or run_dir / "dataset_statistics.json").resolve()
    output = args.output.resolve()
    for source in (checkpoint, config_path, stats_path):
        if not source.is_file():
            raise FileNotFoundError(source)
        if output == source or output in source.parents:
            raise ValueError(f"output {output} must not contain the source {source}")
    if output.exists() and not args.force:
        raise FileExistsError(f"{output} exists; pass --force to replace it")

    source_hashes = {name: sha256_file(path) for name, path in (
        ("checkpoint", checkpoint), ("config", config_path), ("stats", stats_path))}

    state_dict = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    kept, dropped = filter_state_dict(state_dict, tuple(args.drop_prefix))
    unmatched = [p for p in args.drop_prefix if not any(k.startswith(p) for k in dropped)]
    if unmatched:
        raise ValueError(f"drop prefixes matched no tensors: {unmatched}")
    config = export_config(OmegaConf.to_container(OmegaConf.load(config_path), resolve=True), args.set)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".export_", dir=output.parent))
    try:
        (staging / "checkpoints").mkdir()
        torch.save(kept, staging / "checkpoints" / checkpoint.name)
        (staging / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(config)))
        shutil.copyfile(stats_path, staging / "dataset_statistics.json")
        os.chmod(staging, 0o755)
        if output.exists():
            shutil.rmtree(output)
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    after = {name: sha256_file(path) for name, path in (
        ("checkpoint", checkpoint), ("config", config_path), ("stats", stats_path))}
    if after != source_hashes:
        raise RuntimeError("source files changed during export")
    print(json.dumps({
        "output": str(output),
        "tensors_kept": len(kept),
        "tensors_dropped": len(dropped),
        "checkpoint_sha256": sha256_file(output / "checkpoints" / checkpoint.name),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
