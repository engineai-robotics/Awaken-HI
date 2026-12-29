# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Inference entry point for a trained RTC model.

The caller supplies the observation, the inference delay, and the prefix already
committed. The sampler pins that prefix back onto the clean action at every
denoising step, so the first ``delay`` steps of the returned chunk match it.
A delay above the checkpoint cap does not raise. That call restarts from an empty prefix.
"""

from __future__ import annotations

import functools
import logging
import math

import numpy as np

from posttrain.model.checkpoint_bundle import RTCError
from posttrain.server.humanoid_policy import SIM_STATE_DIM, HumanoidPolicy
from posttrain.server.model_loading import load_model

logger = logging.getLogger(__name__)


def delay_steps(latency_s: float, *, action_hz: float, max_prefix_steps: int) -> int:
    """Convert one inference latency into control steps. Do not clamp to the trained cap here; ``infer`` handles an overrun.

    The first call has no previous chunk. Pass ``delay=0`` and do not use this function.
    """
    if isinstance(max_prefix_steps, bool) or not isinstance(max_prefix_steps, int) or max_prefix_steps < 0:
        raise ValueError("max_prefix_steps must be a nonnegative integer")
    latency = float(latency_s)
    hz = float(action_hz)
    if not math.isfinite(latency) or latency < 0:
        raise ValueError("latency_s must be finite and nonnegative")
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("action_hz must be finite and positive")
    return max(1, math.ceil(latency * hz))


def make_prefix(actions, anchor: int, delay: int, *, max_prefix_steps: int, horizon: int):
    """Slice the next ``delay`` frames to commit from a previous action chunk. Returns ``None`` when ``delay == 0``."""
    if isinstance(delay, bool) or not isinstance(delay, int):
        raise ValueError("delay must be an integer")
    if delay == 0:
        return None
    if delay < 0:
        raise ValueError("delay must be nonnegative")
    if isinstance(max_prefix_steps, bool) or not isinstance(max_prefix_steps, int) or delay > max_prefix_steps:
        raise ValueError("delay exceeds the trained prefix range")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or delay >= horizon:
        raise ValueError("delay must leave at least one new action")
    if type(anchor) is not int or anchor < 0:
        raise ValueError("anchor must be a nonnegative integer")
    values = np.asarray(actions, dtype=np.float32)
    end = anchor + delay
    if values.ndim != 2 or values.shape[1] != SIM_STATE_DIM or end > values.shape[0]:
        raise ValueError("prefix source must contain actions[anchor:anchor + delay] with shape (N, 38)")
    if not np.isfinite(values[anchor:end]).all():
        raise ValueError("Committed actions must be finite")
    return values[anchor:end].copy()


class TrainedRTCPolicy:
    """A protocol v2 session with a hard prefix of committed absolute actions."""

    def __init__(self, policy: HumanoidPolicy):
        if policy.rtc_protocol_version != 2 or policy.bundle.selected_mode != "trained":
            raise RTCError("RTC_MODE_MISMATCH", "This loader only serves a trained RTC checkpoint")
        metadata = policy.rtc_capabilities()
        self._policy = policy
        self.horizon = self.action_horizon = int(policy.action_horizon)
        self.max_prefix_steps = int(metadata["max_prefix_steps"])
        self.action_hz = int(policy.bundle.contract["action_hz"])
        self.model_instance_id = policy.model_instance_id
        self.schema_id = metadata["schema_id"]
        self._reset()

    def _reset(self):
        self._policy.reset({
            "rtc_mode": "trained", "execution_mode": "async", "schema_id": self.schema_id,
        })

    def delay_steps(self, latency_s: float) -> int:
        return delay_steps(
            latency_s, action_hz=self.action_hz, max_prefix_steps=self.max_prefix_steps,
        )

    def make_prefix(self, actions, anchor: int, delay: int):
        return make_prefix(
            actions, anchor, delay,
            max_prefix_steps=self.max_prefix_steps, horizon=self.action_horizon,
        )

    def infer(self, *, image, state, prompt: str = "", delay: int = 0, prefix=None) -> dict:
        """Infer one action chunk. ``delay=0`` and ``prefix=None`` are only for the first chunk.

        A ``delay`` above ``max_prefix_steps`` ignores the supplied prefix and restarts from an empty one.
        ``execute_from`` is the index where the caller starts execution.
        """
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ValueError("delay must be a nonnegative integer")
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape != (SIM_STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError("state must be a finite float32 vector of shape (38,)")
        exceeded = delay > self.max_prefix_steps
        if exceeded:
            logger.warning("Delay %s exceeds trained cap %s. Restarting with an empty prefix.",
                           delay, self.max_prefix_steps)
            self._reset()
        used_delay = 0 if exceeded else delay
        if used_delay == 0:
            if not exceeded and prefix is not None and np.asarray(prefix).size:
                raise ValueError("The first chunk requires delay=0 and prefix=None")
            previous = np.empty((0, SIM_STATE_DIM), dtype=np.float32)
        else:
            previous = np.asarray(prefix, dtype=np.float32)
            if previous.shape != (delay, SIM_STATE_DIM) or not np.isfinite(previous).all():
                raise ValueError(f"prefix must contain finite actions with shape ({delay}, 38)")
        result = self._policy.predict_action({
            "image": image,
            "lang": prompt or "",
            "state": state,
            "rtc": {
                "version": 2,
                "mode": "trained",
                "delay_steps": used_delay,
                "previous_actions": previous,
            },
        })
        status = result.get("rtc") or {}
        ready = bool(result.get("ready"))
        reason = "delay_exceeds_trained_max" if exceeded and ready else status.get("reason")
        return {
            "actions": np.asarray(result["actions"], dtype=np.float32),
            "prefix_steps": 0 if exceeded else int(status.get("prefix_steps", 0)),
            "execute_from": used_delay if ready else 0,
            "ready": ready,
            "latency_ms": float(result.get("latency_ms", 0.0)),
            "reason": reason,
        }


def load_policy(ckpt_path, *, device="cuda", use_bf16=True, model_loader=None, base_vlm=None,
                attn_implementation=None, **kwargs) -> TrainedRTCPolicy:
    """Load a trained RTC checkpoint for asynchronous inference.

    ``base_vlm`` relocates the Qwen3-VL backbone weights recorded in the run
    config (a local directory or a Hugging Face model id). ``attn_implementation``
    replaces ``framework.qwenvl.attn_implementation`` (for example ``sdpa`` when
    FlashAttention is not installed).

    ``kwargs`` are forwarded to :class:`~posttrain.server.humanoid_policy.HumanoidPolicy`
    (quaternion order, normalization path and logging). Trained RTC needs full weights.
    """
    if kwargs.get("rtc_protocol_version") not in (None, 2):
        raise RTCError("RTC_MODE_MISMATCH", "Trained RTC requires protocol 2")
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
        expected_rtc_mode="trained",
        **kwargs,
    )
    return TrainedRTCPolicy(policy)


load_trained_policy = load_policy
