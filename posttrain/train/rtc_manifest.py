# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Export trained RTC weights with a shared, self-contained run config."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from posttrain.model.checkpoint_bundle import (
    RTCError, canonical_sha256, get, load_checkpoint_bundle,
    pin_vlm_architecture, sha256_file, trained_metadata, validate_contract,
)


def plain_config(config):
    from omegaconf import OmegaConf
    if hasattr(config, "unwrap"):
        config = config.unwrap()
    return OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config


def source_identity(root):
    root = Path(root).resolve()
    # A frozen training snapshot can intentionally omit .git. Never inherit an
    # unrelated parent checkout's HEAD or pretend that snapshot has a commit.
    commit = None
    if (root / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "posttrain"], cwd=root, text=True).splitlines()
    else:
        names = [str(path.relative_to(root)) for path in (root / "posttrain").rglob("*.py")]
    files = {name: sha256_file(root / name) for name in sorted(set(names))
             if name.endswith(".py") and (root / name).is_file()}
    if not files:
        raise RTCError("RTC_METADATA_INCOMPLETE", "Cannot identify an empty training source snapshot")
    identity = "python_tree_sha256:" + canonical_sha256(files)
    return f"git:{commit};{identity}" if commit else identity


def validate_training_export_config(config):
    config = plain_config(config)
    action = get(config, "framework.action_model", {})
    enabled = get(config, "framework.action_model.rtc.enabled", False)
    maximum = get(config, "framework.action_model.rtc.max_prefix_length", 10)
    horizon = action.get("future_action_window_size", 15) + 1
    if type(enabled) is not bool or type(maximum) is not int or maximum < 0 or (enabled and maximum >= horizon):
        raise RTCError("RTC_METADATA_INVALID", "Invalid effective RTC enabled flag/prefix range")
    if action.get("action_horizon", horizon) != horizon:
        raise RTCError("RTC_METADATA_CONFLICT", "Configured action horizon differs from the future window")
    if not enabled:
        return
    if (get(config, "datasets.vla_data.robot_type") != "humanoid_local_root"
            or get(config, "datasets.vla_data.stats_profile") != "local_root"
            or get(config, "datasets.vla_data.action_mode") != "abs"
            or get(config, "datasets.vla_data.action_chunk_size") != horizon):
        raise RTCError("RTC_METADATA_CONFLICT", "Trained RTC requires absolute humanoid_local_root chunks matching the horizon")
    contract = get(config, "rtc_contract")
    validate_contract(config, contract)
    expected = {"external_action_dim": 38, "model_action_dim": 40, "state_dim": 37,
                "action_hz": 30, "quat_order": "wxyz", "schema_id": "humanoid_abs38_v1"}
    if any(contract[key] != value for key, value in expected.items()):
        raise RTCError("RTC_METADATA_CONFLICT", "Training contract differs from the model/data configuration")


def validate_rtc_training_inputs(config):
    """Check the *actual* normalization selection before constructing the RTC model."""
    from omegaconf import OmegaConf
    enabled = OmegaConf.select(config, "framework.action_model.rtc.enabled", default=False)
    if enabled is False:
        return
    validate_training_export_config(config)
    from posttrain.data.dataset import LE_ROBOT_STATS_FILENAME
    from posttrain.data.stats_contract import validate_local_root_provenance

    data = config.datasets.vla_data
    if data.get("use_unified_stats") is not True:
        raise RTCError("RTC_METADATA_INVALID", "Humanoid RTC training requires unified statistics")
    root = Path(data.dataset_path).expanduser().resolve()
    stats = root / LE_ROBOT_STATS_FILENAME
    if not stats.is_file():
        raise RTCError("RTC_METADATA_INCOMPLETE", f"Missing RTC statistics: {stats}")
    requested = data.get("unified_stats_path")
    if requested and Path(requested).expanduser().resolve() != stats.resolve():
        raise RTCError("RTC_METADATA_CONFLICT", f"Requested statistics differ from loader selection: {stats}")
    unified = json.loads(stats.read_text())
    if not isinstance(unified, dict) or not isinstance(unified.get("local_root"), dict):
        raise RTCError("RTC_METADATA_INCOMPLETE", f"{stats} lacks a local_root profile")
    # The LeRobot loader treats files without a mode key as flat absolute stats.
    if not {"abs", "delta", "rel"}.intersection(unified):
        raise RTCError("RTC_METADATA_INCOMPLETE", f"{stats} lacks the mode key required to select local_root")
    provenance = unified.get("__local_root_provenance__")
    if not isinstance(provenance, dict):
        raise RTCError("RTC_METADATA_INCOMPLETE", "Expected __local_root_provenance__ in unified statistics")
    try:
        validate_local_root_provenance(provenance, chunk_size=data.action_chunk_size)
    except AssertionError as exc:
        raise RTCError("RTC_METADATA_INVALID", str(exc)) from exc
    if int(provenance.get("num_files_bad", 0) or 0) != 0:
        raise RTCError("RTC_METADATA_INVALID", "RTC statistics include invalid files")
    if provenance["method"] == "native_exact_full_valid_ranges":
        selection = provenance.get("selection_sha256")
        if not selection:
            raise RTCError("RTC_METADATA_INCOMPLETE", "Native statistics require a selection_sha256")
        for name in ("READY", "view.json", "loader_validation.json"):
            marker = root / name
            if marker.is_file() and json.loads(marker.read_text()).get("selection_sha256") != selection:
                raise RTCError("RTC_METADATA_CONFLICT", f"Statistics selection differs from {marker}")


def save_training_checkpoint(state_dict, checkpoint, *, config, model, normalization):
    """Single save path used by intermediate and final exports (rank zero only)."""
    from omegaconf import OmegaConf
    config = json.loads(json.dumps(plain_config(config)))
    validate_training_export_config(config)
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite published checkpoint {checkpoint}")
    run_dir = checkpoint.parent.parent
    normalization = Path(normalization).resolve()
    if normalization != (run_dir / "dataset_statistics.json").resolve() or not normalization.is_file():
        raise RTCError("RTC_METADATA_INCOMPLETE", "Training must save dataset_statistics.json in the run directory")
    head = getattr(model, "action_model", None)
    actual = getattr(head, "rtc", None)
    enabled = get(config, "framework.action_model.rtc.enabled", False)
    maximum = get(config, "framework.action_model.rtc.max_prefix_length", 10)
    if not enabled or actual is None or not actual.enabled:
        raise RTCError("RTC_METADATA_CONFLICT", "RTC-enabled export requires the actual trained action head")
    if actual.max_prefix_length != maximum:
        raise RTCError("RTC_METADATA_CONFLICT", "Effective training config and action head disagree")
    config.setdefault("framework", {}).setdefault("action_model", {}).setdefault("rtc", {}).update(
        enabled=enabled, max_prefix_length=maximum)
    config["rtc_metadata"] = trained_metadata(config)
    config.pop("rtc_manifest_required", None)
    pin_vlm_architecture(config)
    source_root = Path(__file__).resolve().parents[2]
    config["training_source_identity"] = source_identity(source_root)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rtc-export-", dir=checkpoint.parent) as temporary:
        staged = Path(temporary) / checkpoint.name
        if checkpoint.suffix == ".safetensors":
            from safetensors.torch import save_file
            # Strict reload needs both Qwen's tied embedding and LM-head names.
            tensors, seen_storages = {}, set()
            for name, value in state_dict.items():
                tensor = value.detach().cpu().contiguous()
                storage_id = tensor.untyped_storage().data_ptr()
                tensors[name] = tensor.clone() if storage_id in seen_storages else tensor
                seen_storages.add(storage_id)
            save_file(tensors, str(staged))
        else:
            import torch
            torch.save(state_dict, staged)
        staged_config = Path(temporary) / "config.yaml"
        OmegaConf.save(OmegaConf.create(config), staged_config)
        load_checkpoint_bundle(staged, config_path=staged_config, normalization_path=normalization)
        # Publish the shared config before the weight, without per-weight copies.
        os.replace(staged_config, run_dir / "config.yaml")
        os.link(staged, checkpoint)
    return checkpoint
