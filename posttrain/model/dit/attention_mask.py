"""Prepare Hugging Face token-validity masks for DiT cross-attention."""

from typing import Optional
from collections.abc import Mapping

import torch


def resolve_vlm_attention_mask(vlm_outputs, vlm_inputs) -> Optional[torch.Tensor]:
    """Prefer a backbone's hidden-sequence mask when it expands input tokens."""
    output_mask = getattr(vlm_outputs, "attention_mask", None)
    if output_mask is None and isinstance(vlm_outputs, Mapping):
        output_mask = vlm_outputs.get("attention_mask")
    return output_mask if output_mask is not None else vlm_inputs.get("attention_mask")


def prepare_vlm_attention_mask(
    encoder_attention_mask: Optional[torch.Tensor],
    vl_embs: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Return a boolean ``(B, S)`` key mask with ``True`` for valid tokens.

    HF boolean or numeric 0/1 masks use the same polarity as PyTorch SDPA's
    boolean masks. Diffusers broadcasts this key mask across heads and queries.
    Numeric masks must be converted: SDPA treats floating masks as additive
    attention biases rather than token validity. UniT prepares its additive
    masks separately and does not use this helper.
    """
    if encoder_attention_mask is None:
        return None
    expected_shape = tuple(vl_embs.shape[:2])
    if encoder_attention_mask.ndim != 2 or tuple(encoder_attention_mask.shape) != expected_shape:
        raise ValueError(
            "encoder_attention_mask must have shape (batch, VLM sequence length) "
            f"{expected_shape}, got {tuple(encoder_attention_mask.shape)}"
        )
    return encoder_attention_mask.to(device=vl_embs.device, dtype=torch.bool)
