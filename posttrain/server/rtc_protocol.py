"""Shared v2 validation/session state; model execution belongs to the transport."""
from numbers import Integral

import numpy as np

from posttrain.model.checkpoint_bundle import RTCError


def require(condition, code, message):
    if not condition:
        raise RTCError(code, message)


def validate_prefix(rtc, mode, *, horizon, max_prefix_steps, bootstrap):
    require(isinstance(rtc, dict), "RTC_MODE_MISMATCH", "RTC object is required")
    require(rtc.get("version") == 2 and type(rtc.get("version")) is int,
            "RTC_MODE_MISMATCH", "RTC version must be 2")
    allowed = {"version", "mode", "delay_steps", "previous_actions"}
    if mode == "inference":
        allowed |= {"max_guidance_weight", "prefix_attention_schedule"}
    require(not (set(rtc) - allowed), "RTC_MODE_MISMATCH", "Unsupported RTC fields")
    require(rtc.get("mode") == mode, "RTC_MODE_MISMATCH", "RTC mode differs from session")
    delay = rtc.get("delay_steps")
    require(isinstance(delay, Integral) and not isinstance(delay, (bool, np.bool_)),
            "DELAY_OUT_OF_RANGE", "delay_steps must be an integer")
    try:
        actions = np.asarray(rtc.get("previous_actions"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RTCError("INVALID_PREFIX", "Cannot decode previous_actions") from exc
    require(actions.ndim == 2 and actions.shape[1] == 38, "INVALID_PREFIX", "Expected [L,38] previous_actions")
    require(np.isfinite(actions).all(), "INVALID_PREFIX", "Previous actions must be finite")
    if len(actions):
        require(np.all(np.linalg.norm(actions[:, 3:7], axis=1) > 1e-8),
                "INVALID_PREFIX", "Previous actions contain a zero quaternion")
    require(not bootstrap or (len(actions) == 0 and delay == 0),
            "INVALID_PREFIX", "The first ready chunk requires an explicit empty prefix")
    if len(actions) == 0:
        require(bootstrap and delay == 0, "INVALID_PREFIX", "Empty prefix is only valid before the first ready chunk")
    elif mode == "trained":
        require(0 < delay == len(actions) <= max_prefix_steps and delay < horizon,
                "DELAY_OUT_OF_RANGE", "Trained prefix must have d=L within the trained range")
    else:
        require(0 <= delay < len(actions) <= horizon, "DELAY_OUT_OF_RANGE", "Inference requires 0<=d<L<=H")
    if mode == "inference":
        weight = rtc.get("max_guidance_weight", 5.0)
        require(not isinstance(weight, bool) and isinstance(weight, (int, float)) and np.isfinite(weight) and weight > 0,
                "INVALID_PREFIX", "Guidance weight must be finite and positive")
        require(rtc.get("prefix_attention_schedule", "exp") in ("exp", "linear", "ones", "zeros"),
                "INVALID_PREFIX", "Invalid guidance schedule")
    return actions, int(delay)


def validate_session_config(config, metadata):
    require(isinstance(config, dict), "RTC_MODE_MISMATCH", "Reset payload is required")
    mode, execution = config.get("rtc_mode"), config.get("execution_mode")
    require(mode in ("off", metadata["selected_mode"]), "RTC_MODE_MISMATCH", "Session mode differs from checkpoint")
    require(execution in ("sync", "async"), "RTC_MODE_MISMATCH", "Invalid execution mode")
    require(config.get("schema_id") == metadata["schema_id"], "SCHEMA_MISMATCH", "Schema mismatch")
    if mode == "off":
        require(config.get("off_reason") == "user_disabled" or
                (execution == "sync" and config.get("off_reason") == "sync"),
                "RTC_MODE_MISMATCH", "Off reason conflicts with execution mode")
    else:
        require(execution == "async", "RTC_MODE_MISMATCH", "RTC requires async execution")


class RTCSession:
    def __init__(self, metadata):
        self.metadata = metadata
        self.owner = None
        self.session_id = None
        self.config = None

    def identity(self, message):
        require(isinstance(message, dict), "SESSION_MISMATCH", "Expected request object")
        require(isinstance(message.get("request_id"), str) and bool(message["request_id"]),
                "SESSION_MISMATCH", "request_id is required")
        require(message.get("model_instance_id") == self.metadata["model_instance_id"],
                "MODEL_INSTANCE_MISMATCH", "Model instance changed")
        require(isinstance(message.get("session_id"), str) and bool(message["session_id"]),
                "SESSION_MISMATCH", "session_id is required")

    def prepare_reset(self, message, owner):
        self.identity(message)
        require(self.owner is None or self.owner == owner, "SESSION_IN_USE", "Another connection controls this model")
        config = message.get("payload")
        validate_session_config(config, self.metadata["rtc"])
        if message["session_id"] == self.session_id:
            require(config == self.config, "SESSION_MISMATCH", "Existing session ID has different settings")
            return False
        return True

    def commit_reset(self, message, owner):
        self.owner, self.session_id = owner, message["session_id"]
        self.config = dict(message["payload"])

    def validate_infer(self, message, owner):
        self.identity(message)
        require(owner == self.owner and message["session_id"] == self.session_id,
                "SESSION_MISMATCH", "Reset this connection/session before inference")
        payload = message.get("payload")
        require(isinstance(payload, dict), "INVALID_PREFIX", "Inference payload is required")
        if self.config["rtc_mode"] == "off":
            require("rtc" not in payload, "RTC_MODE_MISMATCH", "Off sessions must omit RTC")
        return payload

    def invalidate(self):
        self.owner = self.session_id = self.config = None


def envelope(message, *, data=None, error=None, kind="inference_result"):
    result = {"status": "error" if error else "ok", "ok": error is None, "type": kind}
    result.update({key: message.get(key) for key in ("request_id", "session_id", "model_instance_id")})
    if error:
        result["error"] = {"code": getattr(error, "code", "INTERNAL_ERROR"), "message": str(error)}
    else:
        result["data"] = data
    return result
