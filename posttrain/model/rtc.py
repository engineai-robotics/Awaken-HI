"""Inference-time RTC in normalized action space, independent of model/transport.

Reference: Physical-Intelligence/real-time-chunking-kinetix, src/model.py,
commit 1ef051d79358fbe14d66d702cd92f4b890ae40b4 (inference-time branch).
Time runs from noise (0) to action (1). Callers supply already aligned history.
"""
from collections.abc import Callable
import math

import torch


def prefix_weights(start: int, end: int, horizon: int, schedule: str = "exp",
                   *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Official weighting rule; end overrides start, including exhausted history.

    The caller must diagnose insufficient delay coverage before using this rule.
    This numerical helper does not silently redefine the caller's delay budget.
    """
    if any(type(v) is not int for v in (start, end, horizon)):
        raise ValueError("start, end and horizon must be integers")
    if horizon <= 0 or start < 0 or not 0 <= end <= horizon:
        raise ValueError("require horizon > 0, start >= 0 and 0 <= end <= horizon")
    start = min(start, end)
    index = torch.arange(horizon, device=device)
    if schedule == "ones":
        weights = torch.ones(horizon, device=device, dtype=dtype)
    elif schedule == "zeros":
        weights = (index < start).to(dtype)
    elif schedule in ("linear", "exp"):
        weights = (1 + (start - 1 - index.to(dtype)) / (end - start + 1)).clamp(0, 1)
        if schedule == "exp":
            weights = weights * torch.expm1(weights) / math.expm1(1)
    else:
        raise ValueError(f"unsupported schedule: {schedule}")
    return torch.where(index < end, weights, 0)


def guidance_weight(time: float, maximum: float) -> float:
    """Clipped paper coefficient, with the continuous limiting value at 0/1."""
    if not math.isfinite(time) or not 0 <= time <= 1:
        raise ValueError("time must be finite and in [0, 1]")
    if not math.isfinite(maximum) or maximum < 0:
        raise ValueError("maximum must be finite and nonnegative")
    if time in (0, 1):
        return maximum
    return min((time * time + (1 - time) ** 2) / (time * (1 - time)), maximum)


def guided_velocity(velocity_fn: Callable[[torch.Tensor], torch.Tensor],
                    actions: torch.Tensor, time: float, previous: torch.Tensor,
                    weights: torch.Tensor, maximum: float) -> torch.Tensor:
    """Return v + scale * J(x + (1-t)v)^T W(previous - denoised).

    Shapes: actions/previous [B,H,D]; weights [H] or [B,H,D]. Zero-weight
    targets may contain padding/NaNs and are never used in the residual.
    Each call releases its graph and never accumulates parameter .grad fields.
    The caller must create/copy all conditioning tensors outside inference mode;
    cloning actions here cannot repair inference tensors captured by the callback.
    """
    scale = guidance_weight(time, maximum)
    if actions.ndim != 3 or previous.shape != actions.shape:
        raise ValueError("actions and previous must have matching [B,H,D] shapes")
    if not actions.is_floating_point() or not torch.isfinite(actions).all():
        raise ValueError("actions must be finite floating-point values")
    if weights.shape == (actions.shape[1],):
        weights = weights[None, :, None].expand_as(actions)
    elif weights.shape != actions.shape:
        raise ValueError("weights must have shape [H] or [B,H,D]")
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("weights must be finite and in [0,1]")
    active = weights > 0
    if not torch.isfinite(previous[active]).all():
        raise ValueError("weighted history must be finite")
    if scale == 0 or not active.any():
        with torch.no_grad():
            return velocity_fn(actions).detach()
    with torch.inference_mode(False), torch.enable_grad():
        x = actions.detach().clone().requires_grad_(True)
        target = previous.detach().to(x).clone()
        w = weights.detach().to(x).clone()
        velocity = velocity_fn(x)
        if velocity.shape != x.shape:
            raise ValueError("velocity must have the action shape")
        denoised = x + (1 - time) * velocity
        residual = torch.where(w > 0, target - denoised, 0) * w
        correction, = torch.autograd.grad(denoised, x, grad_outputs=residual.detach())
        return (velocity + scale * correction).detach()
