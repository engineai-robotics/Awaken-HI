"""Numerically stable transforms used by flow-matching models."""

from typing import Optional

import torch


def apply_smooth_tanh_bound(
    value: torch.Tensor,
    max_abs: Optional[float],
) -> torch.Tensor:
    """Smoothly bound ``value`` while retaining an identity slope at zero.

    ``max_abs=None`` disables the transform and returns the original tensor.
    The tanh is evaluated in fp32 so fp16/bf16 training remains numerically
    stable, then the result is cast back to the input dtype.
    """

    if max_abs is None:
        return value

    max_abs = float(max_abs)
    if max_abs <= 0.0:
        raise ValueError(f"max_abs must be positive, got {max_abs}")

    bounded = max_abs * torch.tanh(value.float() / max_abs)
    return bounded.to(dtype=value.dtype)
