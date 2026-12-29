"""In-process inference RTC for an ordinary checkpoint.

This loader serves checkpoints whose RTC mode is ``inference``. It pins one
async session and returns the same absolute 38-dim chunk the humanoid policy
produces.
"""

from __future__ import annotations

import functools

import logging
import math

import numpy as np

from posttrain.model.checkpoint_bundle import RTCError
from posttrain.server.humanoid_policy import SIM_STATE_DIM, HumanoidPolicy
from posttrain.server.model_loading import load_model

MAX_GUIDANCE_WEIGHT = 5.0
PREFIX_ATTENTION_SCHEDULE = "exp"
logger = logging.getLogger(__name__)


def delay_steps(latency_s, *, action_hz=30, horizon=50, action_count=0) -> int:
    """Convert one inference latency into a delay, without an extra frame.

    When ``action_count > 0`` and ``horizon - action_count - 1`` is at least 1,
    the result is capped there so the delay still fits inside the remaining prefix.
    """
    latency = max(0.0, float(latency_s))
    steps = max(1, int(math.ceil(latency * float(action_hz))))
    if int(action_count) <= 0 or int(horizon) <= 0:
        return steps
    cap = int(horizon) - int(action_count) - 1
    if cap < 1:
        return steps
    return min(steps, cap)


def make_prefix(actions, anchor, delay, *, horizon) -> np.ndarray | None:
    """Slice the previous chunk from ``anchor`` through at most one horizon.

    ``delay == 0`` returns ``None``. A positive delay must satisfy
    ``0 < delay < L <= horizon``.
    """
    delay = int(delay)
    anchor = int(anchor)
    horizon = int(horizon)
    if delay == 0 and anchor >= 0 and horizon > 0:
        return None
    actions = np.asarray(actions, dtype=np.float32)
    if (
        delay <= 0
        or anchor < 0
        or horizon <= 0
        or actions.ndim != 2
        or actions.shape[1] != SIM_STATE_DIM
        or anchor >= actions.shape[0]
    ):
        raise ValueError("delay > 0 requires a prefix of shape (L, 38) with delay < L")
    rows = np.ascontiguousarray(actions[anchor:anchor + horizon])
    if not (0 < delay < len(rows) <= horizon):
        raise ValueError("inference RTC requires 0 < delay < prefix length <= horizon")
    return rows


class InferenceRTCPolicy:
    """One loaded ordinary checkpoint and its inference-RTC session."""

    def __init__(self, policy: HumanoidPolicy) -> None:
        if getattr(policy, "rtc_protocol_version", None) != 2:
            raise RTCError("RTC_MODE_MISMATCH", "Inference RTC requires protocol 2")
        bundle = getattr(policy, "bundle", None)
        if bundle is None or bundle.selected_mode != "inference":
            raise RTCError("RTC_MODE_MISMATCH", "This loader only serves an ordinary checkpoint")
        self._policy = policy
        contract = bundle.contract or {}
        self.horizon = int(policy.action_horizon)
        self.action_hz = int(contract.get("action_hz", 30))
        self.schema_id = policy.rtc_capabilities()["schema_id"]
        self._policy.reset(
            {
                "rtc_mode": "inference",
                "execution_mode": "async",
                "schema_id": self.schema_id,
            }
        )

    def delay_steps(self, latency_s, *, action_count=0) -> int:
        return delay_steps(
            latency_s,
            action_hz=self.action_hz,
            horizon=self.horizon,
            action_count=action_count,
        )

    def make_prefix(self, actions, anchor, delay):
        return make_prefix(actions, anchor, delay, horizon=self.horizon)

    def _recover(self) -> None:
        """Start a new guidance session with an empty prefix."""
        self._policy.reset(
            {
                "rtc_mode": "inference",
                "execution_mode": "async",
                "schema_id": self.schema_id,
            }
        )

    def infer(
        self,
        *,
        image,
        state,
        prompt="",
        delay=0,
        prefix=None,
        max_guidance_weight=MAX_GUIDANCE_WEIGHT,
        prefix_attention_schedule=PREFIX_ATTENTION_SCHEDULE,
    ) -> dict:
        """Run one chunk.

        The first call must use ``delay=0`` and ``prefix=None``. Later calls pass
        ``0 < delay < L <= horizon`` and the previous absolute actions. When the
        delay covers that prefix, the session drops the history and regenerates
        a full chunk from the current observation. The returned chunk always starts at step 0. Execute
        ``actions[execute_from:]``. Earlier guided steps may differ from the
        supplied prefix.
        """
        delay = int(delay)
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape != (SIM_STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError("state must be a finite float32 vector of shape (38,)")
        if delay < 0:
            raise ValueError("delay must be nonnegative")
        if delay == 0:
            if prefix is not None:
                raise ValueError("The first chunk requires delay=0 and prefix=None")
            previous = np.empty((0, SIM_STATE_DIM), dtype=np.float32)
            sent_delay = 0
        else:
            previous, sent_delay = self._prefix_or_recover(prefix, delay)
        if not isinstance(prompt, str):
            prompt = "" if prompt is None else str(prompt)
        result = self._policy.predict_action(
            {
                "image": image,
                "state": state,
                "prompt": prompt,
                "rtc": {
                    "version": 2,
                    "mode": "inference",
                    "delay_steps": sent_delay,
                    "previous_actions": previous,
                    "max_guidance_weight": float(max_guidance_weight),
                    "prefix_attention_schedule": prefix_attention_schedule,
                },
            }
        )
        rtc = result.get("rtc") or {}
        ready = bool(result.get("ready"))
        return {
            "actions": np.asarray(result["actions"], dtype=np.float32),
            "prefix_steps": int(rtc.get("prefix_steps", 0)),
            "execute_from": sent_delay if ready and sent_delay > 0 else 0,
            "ready": ready,
            "latency_ms": float(result.get("latency_ms", 0.0)),
            "reason": rtc.get("reason", "guided" if sent_delay else "bootstrap"),
        }

    def _prefix_or_recover(self, prefix, delay: int):
        """Use the prefix when ``delay < L``. Otherwise recover to an empty prefix.

        The available history is clipped to one model horizon.
        """
        if prefix is None:
            rows = None
        else:
            rows = np.asarray(prefix, dtype=np.float32)
            if rows.ndim != 2 or rows.shape[1] != SIM_STATE_DIM or not np.isfinite(rows).all():
                raise ValueError("delay > 0 requires a prefix of shape (L, 38) with delay < L")
            rows = np.ascontiguousarray(rows[: self.horizon])
        if rows is not None and 0 < delay < len(rows):
            return rows, delay
        logger.warning(
            "Inference RTC delay is %s steps, past the %s-step prefix. "
            "This call drops the prefix and regenerates a full chunk.",
            delay,
            0 if rows is None else len(rows),
        )
        self._recover()
        return np.empty((0, SIM_STATE_DIM), dtype=np.float32), 0


def load_policy(ckpt_path, *, device="cuda", use_bf16=True, model_loader=None, base_vlm=None,
                attn_implementation=None, **kwargs):
    """Load an ordinary checkpoint for inference RTC.

    ``base_vlm`` relocates the Qwen3-VL backbone weights recorded in the run
    config (a local directory or a Hugging Face model id). ``attn_implementation``
    replaces ``framework.qwenvl.attn_implementation`` (for example ``sdpa`` when
    FlashAttention is not installed).

    ``kwargs`` are forwarded to :class:`~posttrain.server.humanoid_policy.HumanoidPolicy`
    (quaternion order, normalization path, LoRA controls, and so on).
    """
    if kwargs.get("rtc_protocol_version") not in (None, 2):
        raise RTCError("RTC_MODE_MISMATCH", "Inference RTC requires protocol 2")
    kwargs.pop("rtc_protocol_version", None)
    if base_vlm is not None or attn_implementation is not None:
        if model_loader is not None:
            raise ValueError("Pass either base_vlm/attn_implementation or model_loader")
        loader_kwargs = {"base_vlm": base_vlm} if base_vlm is not None else {}
        if attn_implementation is not None:
            loader_kwargs["overrides"] = [f"framework.qwenvl.attn_implementation={attn_implementation}"]
        model_loader = functools.partial(load_model, **loader_kwargs)
    policy = HumanoidPolicy(
        ckpt_path=ckpt_path,
        device=device,
        use_bf16=use_bf16,
        model_loader=model_loader,
        rtc_protocol_version=2,
        expected_rtc_mode="inference",
        **kwargs,
    )
    return InferenceRTCPolicy(policy)


load_inference_policy = load_policy
