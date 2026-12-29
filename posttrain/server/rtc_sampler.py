"""Prepare either a trained prefix or VJP guidance in the current local frame."""
import numpy as np

from posttrain.model.checkpoint_bundle import RTCError
from posttrain.model.rtc import prefix_weights
from .rtc_protocol import validate_prefix


def prepare_sampler(policy, context, pos, quat):
    mode = policy.session_mode
    trained = policy.bundle.selected_mode == "trained"
    kwargs = {"action_prefix": np.empty((1, 0, 40), dtype=np.float32), "prefix_lengths": 0} if trained else {}
    status = {"version": 2, "mode": mode, "applied": False,
              "reason": policy.off_reason if mode == "off" else "bootstrap",
              "prefix_steps": 0, "clip_count": 0, "clip_max_delta": 0.0}
    if mode == "off":
        if context is not None:
            raise RTCError("RTC_MODE_MISMATCH", "Off session must omit RTC")
        return kwargs, status, None
    previous, delay = validate_prefix(
        context, mode, horizon=policy.action_horizon,
        max_prefix_steps=policy._rtc_metadata["max_prefix_steps"], bootstrap=policy._rtc_bootstrap,
    )
    if not len(previous):
        return kwargs, status, None
    if trained:
        normalized, delta = policy._encode_rtc_history(previous, pos, quat)
        status.update(applied=True, reason="prefix_conditioned", prefix_steps=delay,
                      clip_count=int(np.count_nonzero(delta)),
                      clip_max_delta=float(delta.max()) if delta.size else 0.0)
        return {"action_prefix": normalized[None], "prefix_lengths": delay}, status, previous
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
    return {"rtc": guided}, status, None
