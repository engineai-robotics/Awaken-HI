# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Training-time RTC (PI, arXiv:2512.05964, Algorithm 1).

This head integrates noise -> data: t=0 is noise, t=1 is clean. No learnable
parameters are added. Prefix positions remain visible to self attention; only
their velocity loss and Euler updates are masked.
"""
from dataclasses import dataclass
from numbers import Integral

import torch


@dataclass(frozen=True)
class RTCConfig:
    enabled: bool = False
    max_prefix_length: int = 10  # inclusive; measured in action steps, not ms

    @classmethod
    def from_config(cls, config, horizon):
        if config is None:
            return cls()
        unknown = set(config) - {"enabled", "max_prefix_length"}
        if unknown:
            raise ValueError(f"Unknown RTC config keys: {sorted(unknown)}")
        enabled = config.get("enabled", False)
        length = config.get("max_prefix_length", 10)
        if not isinstance(enabled, bool):
            raise ValueError("rtc.enabled must be boolean")
        if isinstance(length, bool) or not isinstance(length, Integral) or length < 0:
            raise ValueError("rtc.max_prefix_length must be a nonnegative integer")
        if enabled and length >= horizon:
            raise ValueError("RTC max_prefix_length must leave at least one postfix action")
        return cls(enabled, int(length))


def make_prefix_mask(lengths, horizon):
    return torch.arange(horizon, device=lengths.device)[None, :] < lengths[:, None]


def sample_prefix_lengths(actions, action_mask, max_prefix_length):
    """Uniform integer d in [0, min(max, contiguous_valid_steps - 1)].

    Short episode tails keep at least one supervised real action. Front padding
    or noncontiguous masks cannot become a supplied clean prefix. No retry or
    CPU RNG is used; each repeated diffusion sample gets its own draw.
    """
    batch, horizon, _ = actions.shape
    if action_mask is None:
        caps = torch.full((batch,), min(max_prefix_length, horizon - 1),
                          device=actions.device, dtype=torch.long)
    else:
        valid = action_mask.to(device=actions.device) > 0
        if valid.ndim == 3:
            valid = valid.all(dim=-1)
        if valid.shape != (batch, horizon):
            raise ValueError("action_mask must match RTC action batch and horizon")
        leading_valid = valid.long().cumprod(dim=1).sum(dim=1)
        caps = (leading_valid - 1).clamp(min=0, max=max_prefix_length)
    return (torch.rand(batch, device=actions.device) * (caps + 1)).long()


def token_timesteps(timesteps, prefix_mask, clean_timestep):
    return torch.where(prefix_mask, clean_timestep, timesteps[:, None])


def prepend_condition_timesteps(action_timesteps, timesteps, count):
    # State and learned future/vision tokens keep the original global timestep.
    # Only ACTION prefix tokens are pinned to the clean endpoint.
    return torch.cat((timesteps[:, None].expand(-1, count), action_timesteps), dim=1)


def prepare_inference_prefix(action_prefix, prefix_lengths, actions, config):
    """Validate a normalized, current-reference (B,P,D) committed prefix.

    Returns an H-padded prefix and a B,H boolean mask. Heterogeneous lengths in
    a batch are supported. No hidden server queue or time-offset guessing.
    """
    if action_prefix is None:
        if prefix_lengths is not None:
            raise ValueError("prefix_lengths requires action_prefix")
        return None, None
    if not config.enabled:
        raise ValueError("Action prefix requires a checkpoint trained with rtc.enabled=true")
    prefix = torch.as_tensor(action_prefix, device=actions.device, dtype=actions.dtype)
    batch, horizon, dim = actions.shape
    if prefix.ndim != 3 or prefix.shape[0] != batch or prefix.shape[2] != dim:
        raise ValueError(f"action_prefix must have shape (B,P,{dim}) with B={batch}")
    width = prefix.shape[1]
    if width > horizon:
        raise ValueError("action_prefix is longer than the action horizon")
    if prefix_lengths is None:
        lengths = torch.full((batch,), width, device=actions.device, dtype=torch.long)
    else:
        lengths = torch.as_tensor(prefix_lengths, device=actions.device)
        if lengths.ndim == 0:
            lengths = lengths.expand(batch)
        if lengths.shape != (batch,) or lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex():
            raise ValueError("prefix_lengths must be an integer scalar or (B,) integer tensor")
        lengths = lengths.long()
    if ((lengths < 0) | (lengths > width) | (lengths > config.max_prefix_length)).any():
        raise ValueError("prefix_lengths exceeds supplied prefix or trained RTC range")
    mask = make_prefix_mask(lengths, horizon)
    padded = torch.zeros_like(actions)
    # Ignore arbitrary padding values outside the declared lengths, including NaN.
    used = mask[:, :width]
    if not torch.isfinite(prefix[used]).all():
        raise ValueError("Committed action_prefix values must be finite")
    padded[:, :width] = torch.where(used[..., None], prefix, 0)
    return padded, mask
