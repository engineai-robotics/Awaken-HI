"""Training-only dropout of an entire proprioceptive condition per sample."""

import math
from typing import Optional

import torch
from torch import nn


class StateConditionDropout(nn.Module):
    """Zero whole samples in ``[B, ...]`` without scaling the retained samples.

    A probability of zero disables dropout, including random-number sampling.
    This module has no parameters or buffers, so it adds no checkpoint tensors.
    """

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = float(probability)
        if not math.isfinite(self.probability) or not 0.0 <= self.probability <= 1.0:
            raise ValueError("state_dropout_prob must be finite and in [0, 1].")

    def forward(self, state: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if state is None or not self.training or self.probability == 0.0:
            return state

        if self.probability == 1.0:
            drop = torch.ones(state.shape[0], device=state.device, dtype=torch.bool)
        else:
            drop = torch.rand(state.shape[0], device=state.device) < self.probability
        drop = drop.reshape((state.shape[0],) + (1,) * (state.ndim - 1))
        # Out-of-place: preserve the original state and share the returned
        # condition across heads without changing labels or geometric references.
        return state.masked_fill(drop, 0)
