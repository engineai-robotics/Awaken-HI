# Copyright 2025 starVLA community. All rights reserved.
# Modifications Copyright (c) 2026 EngineAI.
#
# Derived from StarVLA and substantially modified and refactored by EngineAI.
# StarVLA-derived portions retain their MIT license and attribution; EngineAI
# modifications are licensed under Apache-2.0. See THIRD_PARTY_NOTICES.md.

import torch
from typing import Optional, List
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Dict, Optional, List
from torch.nn.utils.rnn import pad_sequence
from transformers import BatchFeature

from qwen_vl_utils import process_vision_info


from accelerate.logging import get_logger

logger = get_logger(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

# Token-id range of discrete action tokens added to an "-Action" backbone vocabulary.
_ACTION_TOKEN_MIN = 151669
_ACTION_TOKEN_MAX = 153716


import torch.nn as nn


def _processor_pixel_kwargs(qwenvl_config):
    """Validate optional image area limits before loading the backbone."""
    limits = {}
    for key in ("min_pixels", "max_pixels"):
        value = qwenvl_config.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"framework.qwenvl.{key} must be a positive integer")
        limits[key] = value
    if "min_pixels" in limits and "max_pixels" in limits:
        if limits["min_pixels"] > limits["max_pixels"]:
            raise ValueError("framework.qwenvl.min_pixels must not exceed max_pixels")
    return limits


class Qwen3VLInterface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3-VL (Qwen3VLForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        Initialize the Qwen3-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct

        """
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3-VL-2B-Instruct")
        processor_kwargs = _processor_pixel_kwargs(qwenvl_config)

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation=qwenvl_config.get("attn_implementation") or "flash_attention_2",
            dtype=torch.bfloat16,
        )
        processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
        processor.tokenizer.padding_side = "left"

        self.model = model
        self.processor = processor
        self.config = config

        # Expose the text hidden size at the top level, as Qwen2.5-VL does.
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # Only backbones extended with discrete action tokens.
        if "-Action" in model_id:
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to the underlying Qwen3-VL backbone.
        """

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )

        return outputs

    def generate(
        self,
        **kwargs,
    ):
        """
        High-level generation interface (auto-regressive decoding), optionally vision-conditioned.

        Args:
            **kwargs: fully follow raw model.generate() signature.
        Returns:
            GenerateOutput | Model-dependent generation return.
        """
        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def build_qwenvl_inputs(self, images, instructions, solutions=None, **kwargs):
        """
        Build model inputs from raw data (images + instructions + optional solutions).
        Follows the official Qwen3-VL Instruct format: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
        """

        # Create messages: one message per sample
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        for imgs, instruction in zip(images, instructions):
            content = [{"type": "image", "image": img} for img in imgs]

            if "CoT_prompt" in self.config.datasets.vla_data:  # If using a grounding prompt to task
                CoT_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})
            messages.append(msg)

        # Preparation for inference

        batch_inputs = self.processor.apply_chat_template(
        messages,
        tokenize=True,
        padding=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
        )

        # if solutions, mask out the solution tokens in labels
        if solutions is not None:
            action_token_min = _ACTION_TOKEN_MIN
            action_token_max = _ACTION_TOKEN_MAX
            labels = batch_inputs['input_ids'].clone()
            dead_batches = 0
            # For each sequence in the batch, find the first occurrence of an action token.
            for i in range(labels.size(0)):
                seq = labels[i]
                # Create a mask for tokens within the action token range.
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    # Mask out all tokens before the first action token.
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    # If no action token is found, mask the entire sequence.
                    # This yields an all-`-100` label row -> HF CE returns NaN for
                    # that row (silently coerced to 0 downstream). Surface it.
                    seq[:] = IGNORE_INDEX
                    dead_batches += 1

            if dead_batches > 0:
                if not hasattr(self, "_dead_batch_warn_count"):
                    self._dead_batch_warn_count = 0
                self._dead_batch_warn_count += 1
                if self._dead_batch_warn_count <= 10 or self._dead_batch_warn_count % 100 == 0:
                    logger.warning(
                        f"[build_qwenvl_inputs] {dead_batches}/{labels.size(0)} samples had "
                        f"no action token in [{action_token_min},{action_token_max}] -> fully masked "
                        f"labels (CE will be NaN for those rows). Check base_vlm has -Action special "
                        f"tokens."
                    )

            labels[labels == self.processor.tokenizer.pad_token_id] = -100 ## mask out pad tokens as well
            batch_inputs['labels'] = labels

        return batch_inputs.to(self.model.device)




