"""In-process synchronous inference.

The session is ``execution_mode=sync``, ``rtc_mode=off``, ``off_reason=sync``.
Each call omits RTC and returns one absolute chunk. Execute it from step 0
through the end, then call again. A positive ``action_count`` keeps that many
steps; ``-1`` keeps the full horizon.
"""

from __future__ import annotations

import functools

import numpy as np

from posttrain.model.checkpoint_bundle import RTCError
from posttrain.server.humanoid_policy import SIM_STATE_DIM, HumanoidPolicy
from posttrain.server.model_loading import load_model


def ready_for_next(cursor, actions) -> bool:
    """True once ``cursor`` has reached the end of the current sync chunk."""
    rows = np.asarray(actions)
    if rows.ndim != 2 or rows.shape[1] != SIM_STATE_DIM:
        raise ValueError("actions must have shape (L, 38)")
    return int(cursor) >= len(rows)


def _action_count(count, length: int) -> int:
    count = int(count)
    if count == -1:
        return int(length)
    if count < 1:
        raise ValueError("sync action_count must be -1 or a positive length")
    return min(count, int(length))


class SyncPolicy:
    """One loaded checkpoint pinned to synchronous inference."""

    def __init__(self, policy: HumanoidPolicy, *, action_count: int = -1) -> None:
        if getattr(policy, "rtc_protocol_version", None) != 2:
            raise RTCError("RTC_MODE_MISMATCH", "Synchronous inference requires protocol 2")
        _action_count(action_count, 1)
        self._policy = policy
        contract = getattr(getattr(policy, "bundle", None), "contract", None) or {}
        self.horizon = int(policy.action_horizon)
        self.action_hz = int(contract.get("action_hz", 30))
        self.action_count = int(action_count)
        self.schema_id = policy.rtc_capabilities()["schema_id"]
        self._policy.reset(
            {
                "rtc_mode": "off",
                "execution_mode": "sync",
                "off_reason": "sync",
                "schema_id": self.schema_id,
            }
        )

    def infer(self, *, image, state, prompt="", action_count=None) -> dict:
        """Run one chunk with no RTC prefix.

        ``action_count`` overrides the value stored on this policy for this
        call. The returned ``actions`` are the steps to execute.
        """
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape != (SIM_STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError("state must be a finite float32 vector of shape (38,)")
        if not isinstance(prompt, str):
            prompt = "" if prompt is None else str(prompt)
        result = self._policy.predict_action(
            {
                "image": image,
                "state": state,
                "prompt": prompt,
            }
        )
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != SIM_STATE_DIM:
            raise ValueError(f"sync actions must have shape (L, 38), got {actions.shape}")
        keep = _action_count(self.action_count if action_count is None else action_count, len(actions))
        actions = np.ascontiguousarray(actions[:keep])
        rtc = result.get("rtc") or {}
        return {
            "actions": actions,
            "prefix_steps": 0,
            "execute_from": 0,
            "ready": bool(result.get("ready")),
            "latency_ms": float(result.get("latency_ms", 0.0)),
            "reason": rtc.get("reason", "sync"),
        }


def load_policy(ckpt_path, *, device="cuda", use_bf16=True, action_count=-1, model_loader=None,
                base_vlm=None, attn_implementation=None, **kwargs):
    """Load a checkpoint for synchronous inference.

    ``base_vlm`` relocates the Qwen3-VL backbone weights recorded in the run
    config (a local directory or a Hugging Face model id). ``attn_implementation``
    replaces ``framework.qwenvl.attn_implementation`` (for example ``sdpa`` when
    FlashAttention is not installed).

    ``kwargs`` are forwarded to :class:`~posttrain.server.humanoid_policy.HumanoidPolicy`.
    """
    if kwargs.get("rtc_protocol_version") not in (None, 2):
        raise RTCError("RTC_MODE_MISMATCH", "Synchronous inference requires protocol 2")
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
        **kwargs,
    )
    return SyncPolicy(policy, action_count=action_count)


load_sync_policy = load_policy
