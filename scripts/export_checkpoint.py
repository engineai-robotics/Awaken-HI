#!/usr/bin/env python
"""Export a trained run into a minimal inference/post-training bundle.

Writes ``<output>/config.yaml``, ``<output>/dataset_statistics.json`` and
``<output>/checkpoints/<checkpoint name>``. Tensors whose names start with any
``--drop-prefix`` are removed; every other tensor is written unchanged. The
config keeps only the keys that model construction, normalization and the
inference server read. Trained RTC bundles retain their contract. A bound
companion is regenerated when training provenance is available. The source
files are only read.

    python scripts/export_checkpoint.py \\
        --checkpoint /path/to/run/checkpoints/steps_N_pytorch_model.pt \\
        --output /path/to/policy_bundle \\
        --drop-prefix unused_head. \\
        --set framework.qwenvl.base_vlm=Qwen/Qwen3-VL-2B-Instruct
"""

from __future__ import annotations

import argparse
import copy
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

from posttrain.model.checkpoint_bundle import (  # noqa: E402
    RTCError, config_training_rtc, load_checkpoint_bundle, model_contract_sha256, sha256_file,
)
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
    if framework.get("action_model", {}).get("rtc", {}).get("enabled"):
        out.update(_subset(source, ("rtc_contract", "rtc_metadata")))
        out["datasets"]["vla_data"].update(_subset(vla_data, ("default_image_resolution",)))
    cfg = OmegaConf.create(out)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_container(cfg, resolve=True)


def trained_export(bundle, overrides):
    """Keep the verified sampler and architecture even when moving the backbone."""
    source = dict(bundle.config, rtc_contract=bundle.contract)
    source["rtc_metadata"] = {
        k: v for k, v in bundle.training_rtc.items() if k not in ("enabled", "max_prefix_steps")
    }
    config = export_config(source, overrides)
    digest = model_contract_sha256(bundle.config, bundle.contract)
    if (config_training_rtc(config) != bundle.training_rtc
            or model_contract_sha256(config, config.get("rtc_contract")) != digest):
        raise RTCError("RTC_METADATA_CONFLICT", "Export overrides change the trained RTC contract")
    if bundle.manifest:
        provenance = bundle.manifest["provenance"]
    else:
        provenance = {"training_run_id": source.get("run_id"),
                      "training_source_identity": source.get("training_source_identity")}
        if not all(provenance.values()):
            # Older config-only runs may have no source identity to bind.
            return config, None
    config["rtc_manifest_required"] = True
    return config, {
        "schema_version": 1, "training_rtc": bundle.training_rtc, "contract": bundle.contract,
        "model_contract_sha256": digest, "provenance": provenance,
        "resources": {"model_config": "../config.yaml", "normalization": "../dataset_statistics.json"},
    }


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
    bundle = load_checkpoint_bundle(checkpoint, config_path=args.config, normalization_path=args.stats)
    config_path, stats_path = bundle.config_path.resolve(), bundle.normalization_path.resolve()
    output = args.output.resolve()
    for source in (checkpoint, config_path, stats_path):
        if not source.is_file():
            raise FileNotFoundError(source)
        if output == source or output in source.parents:
            raise ValueError(f"output {output} must not contain the source {source}")
    if output.exists() and not args.force:
        raise FileExistsError(f"{output} exists; pass --force to replace it")

    source_hashes = {"checkpoint": bundle.checkpoint_id.removeprefix("sha256:"),
                     "config": sha256_file(config_path), "stats": sha256_file(stats_path)}
    manifest = None
    if bundle.selected_mode == "trained":
        config, manifest = trained_export(bundle, args.set)
    else:
        config = export_config(OmegaConf.to_container(OmegaConf.load(config_path), resolve=True), args.set)
        if config_training_rtc(config)["enabled"]:
            raise RTCError("RTC_METADATA_CONFLICT", "An ordinary checkpoint cannot be exported as trained RTC")

    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file
        state_dict = load_file(str(checkpoint))
    else:
        state_dict = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    kept, dropped = filter_state_dict(state_dict, tuple(args.drop_prefix))
    unmatched = [p for p in args.drop_prefix if not any(k.startswith(p) for k in dropped)]
    if unmatched:
        raise ValueError(f"drop prefixes matched no tensors: {unmatched}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".export_", dir=output.parent))
    try:
        (staging / "checkpoints").mkdir()
        exported = staging / "checkpoints" / checkpoint.name
        if checkpoint.suffix == ".safetensors":
            from safetensors.torch import save_file
            save_file(kept, str(exported))
        else:
            torch.save(kept, exported)
        (staging / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(config)))
        shutil.copyfile(stats_path, staging / "dataset_statistics.json")
        if manifest is not None:
            manifest.update(checkpoint_sha256=sha256_file(exported), normalization_sha256=source_hashes["stats"])
            exported.with_name(exported.name + ".rtc.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if bundle.selected_mode == "trained":
            load_checkpoint_bundle(exported)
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
