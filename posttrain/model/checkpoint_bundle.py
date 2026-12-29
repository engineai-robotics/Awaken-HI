"""Resolve and verify ordinary and trained RTC checkpoints before model construction.

This module does not deserialize weights or import the training/model stack.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

from posttrain.model.config_compat import upgrade_legacy_keys
from posttrain.model.registry import DEFAULT_ACTION_HEAD, DEFAULT_BACKBONE, DEFAULT_POLICY


TRAINED_SAMPLER = "trained_prefix_cond_v1"


def prefix_encoding(config):
    no_clip = get(config, "datasets.vla_data.joint_no_clip", False)
    if type(no_clip) is not bool:
        fail("RTC_METADATA_INVALID", "joint_no_clip must be boolean")
    return "local_root_q99_joint_no_clip_v1" if no_clip else "local_root_q99_clip_v1"


def trained_metadata(config):
    return {
        "method": "prefix_conditioning_v1", "sampler_id": TRAINED_SAMPLER,
        "supports_empty_prefix": True, "prefix_encoding": prefix_encoding(config),
    }


class RTCError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def fail(code, message):
    raise RTCError(code, message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def get(config, key, default=None):
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


# Machine paths and deployment settings deliberately do not participate.
_ACTION_DEFAULTS = {
    "action_model_type": "DiT-B", "hidden_size": 1024, "action_dim": 7,
    "state_dim": 0, "action_horizon": 16, "future_action_window_size": 15, "past_action_window_size": 0,
    "add_pos_embed": True, "max_seq_len": 1024, "num_target_vision_tokens": 32,
    "num_timestep_buckets": 1000, "num_inference_timesteps": 4,
    "noise_beta_alpha": 1.5, "noise_beta_beta": 1.0, "noise_s": 0.999,
    "use_action_head_stability": False, "use_action_conditioning_layernorm": False,
}
_DIT_DEFAULTS = {
    "num_layers": 12, "dropout": 0.1, "attention_bias": True,
    "activation_fn": "gelu-approximate", "upcast_attention": False,
    "norm_type": "ada_norm", "norm_elementwise_affine": False,
    "norm_eps": 1e-5, "max_num_positional_embeddings": 512,
    "final_dropout": True, "positional_embeddings": "sinusoidal",
    "interleave_self_attention": False, "cross_attention_dim": None,
    "output_dim": 26, "adaln_scale_tanh_max": None, "adaln_shift_tanh_max": None,
}


def model_contract(config, contract):
    action = get(config, "framework.action_model", {})
    rtc = action.get("rtc", {})
    enabled = rtc.get("enabled", False)
    if type(enabled) is not bool:
        fail("RTC_METADATA_INVALID", "rtc.enabled must be boolean")
    length = rtc.get("max_prefix_length", 10)
    if type(length) is not int or length < 0:
        fail("RTC_METADATA_INVALID", "rtc.max_prefix_length must be a nonnegative integer")
    dim = dict(_ACTION_DEFAULTS)
    dim["action_horizon"] = action.get("future_action_window_size", 15) + 1
    dim.update({key: action[key] for key in dim if key in action})
    dit = dict(_DIT_DEFAULTS)
    source_dit = action.get("diffusion_model_cfg", {})
    dit.update({key: source_dit[key] for key in dit if key in source_dit})
    # Explicit architecture overrides also affect tensor shape.
    for key in ("num_attention_heads", "attention_head_dim", "input_embedding_dim"):
        if key in source_dit:
            dit[key] = source_dit[key]
    return {
        "schema_version": 1, "framework": get(config, "framework.policy_type", DEFAULT_POLICY),
        "backbone_type": get(config, "framework.backbone_type", DEFAULT_BACKBONE),
        "action_head_type": get(config, "framework.action_head_type", DEFAULT_ACTION_HEAD),
        "vl_hidden_dim": get(config, "framework.qwenvl.vl_hidden_dim"),
        "vlm_architecture": get(config, "framework.qwenvl.model_type",
                                Path(str(get(config, "framework.qwenvl.base_vlm", ""))).name),
        "vision": {key: get(config, "datasets.vla_data." + key) for key in ("image_size", "default_image_resolution")},
        "vlm_pixels": {key: get(config, "framework.qwenvl." + key) for key in ("min_pixels", "max_pixels")},
        "action_model": dim, "diffusion_model": dit,
        "rtc": {"enabled": enabled, "max_prefix_length": length},
        "attention_mask": "vlm_padding_v1" if enabled else "legacy_unmasked",
        "normalization": {"joint_no_clip": get(config, "datasets.vla_data.joint_no_clip", False),
                          "stats_profile": get(config, "datasets.vla_data.stats_profile"),
                          "robot_type": get(config, "datasets.vla_data.robot_type"),
                          "use_unified_stats": get(config, "datasets.vla_data.use_unified_stats", False)},
        "contract": deepcopy(contract),
    }


def model_contract_sha256(config, contract):
    return canonical_sha256(model_contract(config, contract))


def pin_vlm_architecture(config):
    """Keep the v1 architecture identity when a deployment relocates base_vlm.

    Recording the existing fallback explicitly preserves already published
    digests. It does not change the backbone factory's supported model names.
    """
    qwenvl = get(config, "framework.qwenvl")
    if isinstance(qwenvl, dict) and "base_vlm" in qwenvl and "model_type" not in qwenvl:
        qwenvl["model_type"] = Path(str(qwenvl["base_vlm"])).name


def _read_config(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)


def _resource(parent, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        fail("RTC_METADATA_INVALID", "resources must contain relative nonempty paths")
    path = (parent / value).resolve()
    if not path.is_file():
        fail("RTC_METADATA_INCOMPLETE", f"Missing bundle resource: {path}")
    return path


def _provenance(value):
    if not isinstance(value, dict):
        fail("RTC_METADATA_INVALID", "Missing provenance")
    for key in ("training_run_id", "training_source_identity"):
        item = value.get(key)
        if not isinstance(item, str) or not item.strip() or "<" in item or item.lower() in {"unknown", "todo"}:
            fail("RTC_METADATA_INVALID", f"Missing concrete provenance.{key}")


def config_training_rtc(config):
    """Read the run-level declaration without requiring checkpoint sidecars."""
    rtc = get(config, "framework.action_model.rtc", {})
    training = {"enabled": rtc.get("enabled", False)}
    metadata = config.get("rtc_metadata", {})
    if not isinstance(metadata, dict):
        fail("RTC_METADATA_INVALID", "rtc_metadata must be an object")
    if not training["enabled"] and metadata:
        fail("RTC_METADATA_CONFLICT", "Disabled RTC cannot declare a trained sampler")
    if training["enabled"]:
        fields = ("method", "sampler_id", "supports_empty_prefix", "prefix_encoding")
        if any(key not in metadata for key in fields):
            fail("RTC_METADATA_INCOMPLETE", "Training RTC requires rtc_metadata in config.yaml")
        training.update({key: metadata[key] for key in fields})
        training["max_prefix_steps"] = rtc.get("max_prefix_length", 10)
    return training


@dataclass
class CheckpointBundle:
    checkpoint_path: Path
    config: dict
    norm_stats: dict
    manifest: dict | None
    checkpoint_id: str
    selected_mode: str
    source: str
    training_enabled: bool | None
    config_path: Path
    normalization_path: Path

    @property
    def training_rtc(self):
        if self.manifest is not None:
            return self.manifest["training_rtc"]
        return config_training_rtc(self.config) if self.source == "checkpoint_config" else {"enabled": None}

    @property
    def contract(self):
        return self.manifest["contract"] if self.manifest is not None else (self.config.get("rtc_contract") or {})


def _companion_path(checkpoint):
    paths = (checkpoint.with_name(checkpoint.name + ".rtc.json"), checkpoint.with_suffix(".rtc.json"))
    found = [path for path in paths if path.exists()]
    if len(found) > 1:
        fail("RTC_METADATA_CONFLICT", "Multiple RTC companions for one checkpoint")
    if found:
        return found[0]
    index_path = checkpoint.parent / "rtc_bundle_index.json"
    if index_path.exists():
        try:
            entries = json.loads(index_path.read_text())["checkpoints"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            fail("RTC_METADATA_INVALID", f"Invalid bundle index: {exc}")
        if not isinstance(entries, dict):
            fail("RTC_METADATA_INVALID", "Invalid bundle index structure")
        if checkpoint.name in entries:
            fail("RTC_METADATA_INCOMPLETE", "Required RTC companion listed in bundle index is missing")
    return None


def check_ordinary_config(config):
    if OmegaConf.select(config, "rtc_manifest_required", default=False):
        fail("RTC_METADATA_INCOMPLETE", "This checkpoint requires its bound companion")
    if (OmegaConf.select(config, "framework.action_model.rtc.enabled", default=False)
            or OmegaConf.select(config, "rtc_metadata")):
        fail("RTC_MODE_MISMATCH", "A trained RTC checkpoint requires protocol v2")


def check_ordinary_checkpoint(checkpoint):
    """Protect the plain loader even when it receives a config override."""
    companion = _companion_path(checkpoint)
    if companion is not None:
        try:
            marker = json.loads(companion.read_text())["training_rtc"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise RTCError("RTC_MODE_MISMATCH", "Invalid RTC companion for a plain checkpoint") from exc
        if not isinstance(marker, dict) or set(marker) != {"enabled"} or marker["enabled"] is not False:
            fail("RTC_MODE_MISMATCH", "A trained RTC checkpoint requires protocol v2")
    config_path = checkpoint.parent.parent / "config.yaml"
    if config_path.is_file():
        check_ordinary_config(OmegaConf.load(config_path))


def validate_contract(config, contract):
    """Match the declared action layout to the effective model and dataset."""
    if not isinstance(contract, dict):
        fail("RTC_METADATA_INVALID", "Missing model contract")
    for key in ("action_horizon", "action_hz", "external_action_dim", "model_action_dim", "state_dim"):
        if type(contract.get(key)) is not int or contract[key] < (0 if key == "state_dim" else 1):
            fail("RTC_METADATA_INVALID", f"Invalid contract.{key}")
    for key in ("action_mode", "quat_order", "schema_id", "state_gripper_semantics"):
        value = contract.get(key)
        if (not isinstance(value, str) or not value.strip() or "<" in value
                or value.strip().lower() in {"unknown", "todo"}):
            fail("RTC_METADATA_INVALID", f"Invalid contract.{key}")
    action = get(config, "framework.action_model", {})
    future = action.get("future_action_window_size", 15)
    if type(future) is not int or future < 0:
        fail("RTC_METADATA_INVALID", "Invalid future action window")
    expected = {"action_horizon": future + 1, "model_action_dim": action.get("action_dim", 7),
                "state_dim": action.get("state_dim", 0),
                "action_mode": get(config, "datasets.vla_data.action_mode", "abs")}
    if action.get("action_horizon", future + 1) != future + 1:
        fail("RTC_METADATA_CONFLICT", "Action horizon conflicts with future window")
    if any(contract[k] != v for k, v in expected.items()):
        fail("RTC_METADATA_CONFLICT", "Declared dimensions/action mode conflict with config")


def load_checkpoint_bundle(checkpoint, *, config_path=None, normalization_path=None,
                           supported_samplers=(TRAINED_SAMPLER,), is_lora=False,
                           legacy_normalization_path=None):
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.suffix not in {".pt", ".pth", ".safetensors"} or not checkpoint.is_file():
        fail("RTC_METADATA_INVALID", f"Unsupported or missing checkpoint: {checkpoint}")
    companion = _companion_path(checkpoint)
    manifest = None
    used_legacy_stats = False
    disabled_marker = False
    if companion is not None:
        try:
            manifest = json.loads(companion.read_text())
        except (ValueError, OSError) as exc:
            fail("RTC_METADATA_INVALID", f"Invalid RTC companion: {exc}")
        if not isinstance(manifest, dict):
            fail("RTC_METADATA_INVALID", "RTC companion must be an object")
        # A legacy explicit opt-out is only a marker and carries no resources.
        marker = manifest.get("training_rtc")
        if (set(manifest) == {"training_rtc"} and isinstance(marker, dict)
                and set(marker) == {"enabled"} and marker["enabled"] is False):
            disabled_marker = True
            manifest = None
    if manifest is not None:
        if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
            fail("RTC_METADATA_INVALID", "Unsupported RTC manifest schema")
        resources = manifest.get("resources", {})
        if not isinstance(resources, dict):
            fail("RTC_METADATA_INVALID", "Manifest resources must be an object")
        cfg_path = _resource(companion.parent, resources.get("model_config"))
        stats_path = _resource(companion.parent, resources.get("normalization"))
        if config_path and Path(config_path).resolve() != cfg_path:
            fail("RTC_METADATA_CONFLICT", "Config override conflicts with manifest resources")
        if normalization_path and Path(normalization_path).resolve() != stats_path:
            fail("RTC_METADATA_CONFLICT", "Statistics override conflicts with manifest resources")
    else:
        run = checkpoint.parent.parent
        cfg_path = Path(config_path) if config_path else run / "config.yaml"
        if config_path and (run / "config.yaml").is_file() and cfg_path.resolve() != (run / "config.yaml").resolve():
            check_ordinary_config(OmegaConf.load(run / "config.yaml"))
        stats_path = Path(normalization_path) if normalization_path else run / "dataset_statistics.json"
        # Only unmarked legacy LoRA may inherit statistics from its base run.
        # Explicit paths and declared bundle resources must never fall back.
        if (is_lora and normalization_path is None and not stats_path.exists()
                and legacy_normalization_path is not None):
            stats_path = Path(legacy_normalization_path)
            used_legacy_stats = True
    try:
        config = _read_config(cfg_path)
        stats = json.loads(stats_path.read_text())
    except (ValueError, OSError, OmegaConfBaseException, YAMLError) as exc:
        fail("RTC_METADATA_INCOMPLETE", f"Cannot read checkpoint resources: {exc}")
    checksum = sha256_file(checkpoint)
    if not isinstance(config, dict) or not isinstance(stats, dict):
        fail("RTC_METADATA_INVALID", "Config/statistics must be objects")
    for key in ("framework", "framework.action_model", "framework.action_model.diffusion_model_cfg",
                "framework.qwenvl", "datasets", "datasets.vla_data"):
        if not isinstance(get(config, key, {}), dict):
            fail("RTC_METADATA_INVALID", f"Config {key} must be an object")
    upgrade_legacy_keys(config)
    rtc_config = get(config, "framework.action_model.rtc", {})
    if not isinstance(rtc_config, dict) or type(rtc_config.get("enabled", False)) is not bool:
        fail("RTC_METADATA_INVALID", "Config rtc.enabled must be boolean")
    maximum = rtc_config.get("max_prefix_length", 10)
    if type(maximum) is not int or maximum < 0:
        fail("RTC_METADATA_INVALID", "rtc.max_prefix_length must be a nonnegative integer")
    if disabled_marker and rtc_config.get("enabled"):
        fail("RTC_METADATA_CONFLICT", "Disabled RTC marker conflicts with config")
    source = "checkpoint_manifest"
    if manifest is None:
        if get(config, "rtc_manifest_required", False):
            fail("RTC_METADATA_INCOMPLETE", "This legacy checkpoint requires a bound companion")
        if used_legacy_stats and (rtc_config.get("enabled", False) or "rtc_metadata" in config):
            fail("RTC_METADATA_INCOMPLETE", "Declared RTC configuration requires its own statistics")
        if "enabled" not in rtc_config:
            if "rtc_metadata" in config:
                fail("RTC_METADATA_INCOMPLETE", "rtc_metadata requires an explicit rtc.enabled flag")
            pin_vlm_architecture(config)
            return CheckpointBundle(checkpoint, config, stats, None, "sha256:" + checksum,
                                    "inference", "legacy_absent", None, cfg_path, stats_path)
        source = "checkpoint_config"
        declaration = {"training_rtc": config_training_rtc(config), "contract": config.get("rtc_contract")}
        if not rtc_config["enabled"] and declaration["contract"] is None:
            pin_vlm_architecture(config)
            return CheckpointBundle(checkpoint, config, stats, None, "sha256:" + checksum,
                                    "inference", source, False, cfg_path, stats_path)
    else:
        declaration = manifest
    training = declaration.get("training_rtc")
    if not isinstance(training, dict) or type(training.get("enabled")) is not bool:
        fail("RTC_METADATA_INVALID", "training_rtc.enabled must be boolean")
    enabled = training["enabled"]
    if "enabled" in rtc_config and rtc_config["enabled"] != enabled:
        fail("RTC_METADATA_CONFLICT", "Config RTC flag conflicts with training declaration")
    effective = config.setdefault("framework", {}).setdefault("action_model", {}).setdefault("rtc", {})
    effective["enabled"] = enabled
    contract = declaration.get("contract")
    validate_contract(config, contract)
    if enabled:
        if is_lora:
            fail("RTC_BACKEND_UNAVAILABLE", "Trained LoRA combined identity is not supported")
        if (training.get("method") != "prefix_conditioning_v1"
                or training.get("prefix_encoding") != prefix_encoding(config)
                or training.get("supports_empty_prefix") is not True):
            fail("RTC_METADATA_INVALID", "Unsupported trained RTC contract")
        if training.get("sampler_id") not in supported_samplers:
            fail("RTC_BACKEND_UNAVAILABLE", "Trained RTC sampler is unavailable")
        length = training.get("max_prefix_steps")
        if type(length) is not int or not 0 <= length < contract["action_horizon"]:
            fail("RTC_METADATA_INVALID", "Invalid trained prefix range")
        if "max_prefix_length" in effective and effective["max_prefix_length"] != length:
            fail("RTC_METADATA_CONFLICT", "RTC prefix range conflicts with config")
        effective["max_prefix_length"] = length
    elif set(training) != {"enabled"}:
        fail("RTC_METADATA_INVALID", "Disabled training RTC must omit trained-only fields")
    if manifest is not None:
        if "rtc_contract" in config and config["rtc_contract"] != contract:
            fail("RTC_METADATA_CONFLICT", "Config contract conflicts with companion")
        if "rtc_metadata" in config and config_training_rtc(config) != training:
            fail("RTC_METADATA_CONFLICT", "Config RTC metadata conflicts with companion")
        _provenance(manifest.get("provenance"))
        for key, actual in (("checkpoint_sha256", checksum),
                            ("normalization_sha256", sha256_file(stats_path)),
                            ("model_contract_sha256", model_contract_sha256(config, contract))):
            if manifest.get(key) != actual:
                fail("RTC_METADATA_CONFLICT", f"Digest mismatch: {key}")
    pin_vlm_architecture(config)
    return CheckpointBundle(checkpoint, config, stats, manifest, "sha256:" + checksum,
                            "trained" if enabled else "inference", source, enabled,
                            cfg_path, stats_path)
