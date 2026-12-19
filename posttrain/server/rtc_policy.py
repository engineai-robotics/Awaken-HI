"""Session metadata for ordinary checkpoints."""
from posttrain.model.checkpoint_bundle import RTCError


def rtc_metadata(bundle):
    rtc_config = bundle.config.get("framework", {}).get("action_model", {}).get("rtc") or {}
    no_clip = bundle.config.get("datasets", {}).get("vla_data", {}).get("joint_no_clip") is True
    return {
        "version": 2, "selection": "auto", "selected_mode": bundle.selected_mode,
        "source": "checkpoint_config" if "enabled" in rtc_config else "legacy_absent",
        "method": "vjp_guidance_v1", "sampler_id": "flow_matching_vjp_v1",
        "supports_empty_prefix": True,
        "prefix_encoding": "local_root_q99_joint_no_clip_v1" if no_clip else "local_root_q99_clip_v1",
        "previous_action_dim": 38,
        "return_layout": "full_chunk",
        "schema_id": bundle.contract.get("schema_id", "humanoid_abs38_v1"),
    }


def validate_sampler(head):
    if not getattr(head, "supports_rtc", False):
        raise RTCError("RTC_BACKEND_UNAVAILABLE", "Action head does not support VJP guidance")


def validate_policy_contract(bundle, *, quat_order, horizon, action_mode):
    if not bundle.contract:
        return
    expected = {"external_action_dim": 38, "model_action_dim": 40, "state_dim": 37,
                "action_horizon": horizon, "action_hz": 30, "action_mode": action_mode,
                "quat_order": quat_order, "schema_id": "humanoid_abs38_v1"}
    if any(bundle.contract.get(key) != value for key, value in expected.items()):
        raise RTCError("SCHEMA_MISMATCH", "Bundle does not match this policy service contract")
