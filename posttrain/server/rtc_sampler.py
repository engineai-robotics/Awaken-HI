"""Prepare v2 sampler arguments for ordinary checkpoints."""
from posttrain.model.checkpoint_bundle import RTCError
from posttrain.model.rtc import prefix_weights
from .rtc_protocol import validate_prefix


def prepare_sampler(policy, context, pos, quat):
    mode = policy.session_mode
    status = {"version": 2, "mode": mode, "applied": False,
              "reason": policy.off_reason if mode == "off" else "bootstrap",
              "prefix_steps": 0, "clip_count": 0, "clip_max_delta": 0.0}
    if mode == "off":
        if context is not None:
            raise RTCError("RTC_MODE_MISMATCH", "Off session must omit RTC")
        return {}, status
    if mode != "inference":
        raise RTCError("RTC_MODE_MISMATCH", "Unknown sampler mode")
    previous, delay = validate_prefix(context, horizon=policy.action_horizon, bootstrap=policy._rtc_bootstrap)
    if not len(previous):
        return {}, status
    # v1 and v2 share the float64 coordinate conversion and normalization order.
    guided, details = policy._prepare_rtc(
        {"version": 1, "previous_actions": previous, "delay_steps": delay,
         "max_guidance_weight": context.get("max_guidance_weight", 5.0)}, "v2", pos, quat,
    )
    if "prefix_attention_schedule" in context:
        guided["weights"] = prefix_weights(delay, len(previous), policy.action_horizon,
                                           context["prefix_attention_schedule"]).numpy()
    status.update(applied=True, reason="guided", prefix_steps=len(previous),
                  clip_count=details["clip_count"], clip_max_delta=details["clip_max_delta"])
    return {"rtc": guided}, status
