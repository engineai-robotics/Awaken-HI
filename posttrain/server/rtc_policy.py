"""Sampler selection and protocol v2 metadata for humanoid checkpoints."""
from posttrain.model.checkpoint_bundle import RTCError, prefix_encoding


def rtc_metadata(bundle):
    trained = bundle.selected_mode == "trained"
    training = bundle.training_rtc
    return {
        "version": 2, "selection": "auto", "selected_mode": bundle.selected_mode,
        "source": bundle.source, "training_enabled": bundle.training_enabled,
        "method": training["method"] if trained else "vjp_guidance_v1",
        "sampler_id": training["sampler_id"] if trained else "flow_matching_vjp_v1",
        "max_prefix_steps": training.get("max_prefix_steps"),
        "supports_empty_prefix": True, "prefix_encoding": prefix_encoding(bundle.config),
        "previous_action_dim": 38, "return_layout": "full_chunk",
        "schema_id": bundle.contract.get("schema_id", "humanoid_abs38_v1"),
    }


def validate_sampler(bundle, head):
    enabled = getattr(getattr(head, "rtc", None), "enabled", False)
    if enabled != (bundle.selected_mode == "trained"):
        raise RTCError("RTC_METADATA_CONFLICT", "Action head RTC setting differs from bundle")
    if enabled:
        if not getattr(head, "supports_trained_rtc", False):
            raise RTCError("RTC_BACKEND_UNAVAILABLE", "Action head lacks the trained sampler")
        if head.rtc.max_prefix_length != bundle.training_rtc["max_prefix_steps"]:
            raise RTCError("RTC_METADATA_CONFLICT", "Action head prefix range differs from bundle")
    elif not getattr(head, "supports_rtc", False):
        raise RTCError("RTC_BACKEND_UNAVAILABLE", "Action head does not support VJP guidance")


def validate_policy_contract(bundle, *, quat_order, horizon, action_mode):
    if not bundle.contract:
        return
    expected = {"external_action_dim": 38, "model_action_dim": 40, "state_dim": 37,
                "action_horizon": horizon, "action_hz": 30, "action_mode": action_mode,
                "quat_order": quat_order, "schema_id": "humanoid_abs38_v1"}
    if any(bundle.contract.get(key) != value for key, value in expected.items()):
        raise RTCError("SCHEMA_MISMATCH", "Bundle does not match this policy service contract")
