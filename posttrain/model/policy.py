"""A VLM backbone with a flow-matching action head.

The backbone and the head are resolved through
:mod:`posttrain.model.registry`, which defaults to Qwen3-VL and the
flow-matching DiT. Module attribute names are part of the checkpoint
contract and stay fixed whichever implementation is selected:
``qwen_vl_interface``, ``action_model``, ``action_conditioning_layernorm``.
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from posttrain.model.dit.attention_mask import resolve_vlm_attention_mask
from posttrain.model.dit.state_dropout import StateConditionDropout
from posttrain.model.images import to_pil_preserve
from posttrain.model.registry import build_action_head, build_backbone, get_policy_class, policy_type
from posttrain.train.trainer_tools import resize_images


class FlowMatchingPolicy(nn.Module):
    def __init__(self, config=None, **kwargs) -> None:
        super().__init__()
        self.config = config
        self.state_input_dropout = StateConditionDropout(
            getattr(config.framework.action_model, "state_dropout_prob", 0.0)
        )
        if self.state_input_dropout.probability > 0.0 and bool(
            getattr(config.framework.action_model, "use_embodiment_aware", False)
        ):
            raise ValueError("state_dropout_prob > 0 is incompatible with an embodiment-specific head.")
        # The backbone is built first: the head's cross-attention width is
        # taken from the backbone that was actually loaded.
        self.qwen_vl_interface = build_backbone(config)
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = (
            self.qwen_vl_interface.model.config.hidden_size
        )
        self.action_model = build_action_head(self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

        self.use_stability_fixes = bool(
            getattr(config.framework.action_model, "use_action_head_stability", False)
        )
        use_conditioning_layernorm = self.use_stability_fixes and bool(
            getattr(config.framework.action_model, "use_action_conditioning_layernorm", False)
        )
        hidden_size = self.qwen_vl_interface.model.config.hidden_size
        self.action_conditioning_layernorm = (
            nn.LayerNorm(hidden_size) if use_conditioning_layernorm else None
        )

    def _prepare_action_conditioning(self, last_hidden: torch.Tensor) -> torch.Tensor:
        if not self.use_stability_fixes:
            return last_hidden
        hidden = last_hidden.float()
        if self.action_conditioning_layernorm is not None:
            ln = self.action_conditioning_layernorm
            hidden = F.layer_norm(
                hidden,
                ln.normalized_shape,
                ln.weight.float(),
                ln.bias.float(),
                ln.eps,
            )
        return hidden

    def forward(self, examples: List[dict] = None, **kwargs):
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        action_loss_mask = (
            [example["action_loss_mask"] for example in examples]
            if "action_loss_mask" in examples[0]
            else None
        )

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, instructions=instructions
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        backbone_attention_mask = resolve_vlm_attention_mask(qwenvl_outputs, qwen_inputs)
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(
                device=last_hidden.device, dtype=torch.bool
            )

        action_dtype = torch.float32 if self.use_stability_fixes else last_hidden.dtype
        autocast_ctx = (
            torch.autocast("cuda", enabled=False)
            if self.use_stability_fixes
            else torch.autocast("cuda", dtype=torch.float32)
        )
        with autocast_ctx:
            actions = torch.tensor(np.array(actions), device=last_hidden.device, dtype=action_dtype)
            actions_target = actions[:, -(self.future_action_window_size + 1) :, :]
            last_hidden_for_action = self._prepare_action_conditioning(last_hidden)

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4)
                if self.config and self.config.trainer
                else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden_for_action.repeat(repeated_diffusion_steps, 1, 1)
            backbone_mask_repeated = (
                backbone_attention_mask.repeat(repeated_diffusion_steps, 1)
                if backbone_attention_mask is not None
                else None
            )

            state_repeated = None
            if state is not None:
                state = torch.tensor(np.array(state), device=last_hidden.device, dtype=action_dtype)
                condition_state = self.state_input_dropout(state)
                state_repeated = condition_state.repeat(repeated_diffusion_steps, 1, 1)

            action_mask_repeated = None
            if action_loss_mask is not None:
                action_mask = torch.tensor(
                    np.array(action_loss_mask), device=last_hidden.device, dtype=action_dtype
                )
                action_mask = action_mask[:, -(self.future_action_window_size + 1) :]
                action_mask_repeated = action_mask.repeat(repeated_diffusion_steps, 1)

            action_loss = self.action_model(
                last_hidden_repeated,
                actions_target_repeated,
                state_repeated,
                encoder_attention_mask=backbone_mask_repeated,
                action_mask=action_mask_repeated,
            )
            action_diagnostics = getattr(self.action_model, "last_forward_diagnostics", None)

        output = {"action_loss": action_loss}
        rtc_metrics = getattr(self.action_model, "last_rtc_metrics", None)
        if rtc_metrics:
            output.update({f"debug/{key}": float(value) for key, value in rtc_metrics.items()})
        if action_diagnostics:
            output.update({f"debug/{key}": value for key, value in action_diagnostics.items()})
        return output

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs):
        if type(examples) is not list:
            examples = [examples]
        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, instructions=instructions
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        backbone_attention_mask = resolve_vlm_attention_mask(qwenvl_outputs, qwen_inputs)
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(
                device=last_hidden.device, dtype=torch.bool
            )

        last_hidden_for_action = self._prepare_action_conditioning(last_hidden)
        state_dtype = torch.float32 if self.use_stability_fixes else last_hidden.dtype
        state = (
            torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=state_dtype)
            if state is not None
            else None
        )
        sampler_kwargs = {
            key: kwargs[key] for key in ("rtc", "rtc_legacy", "action_prefix", "prefix_lengths",
                                         "initial_noise", "empty_prefix_from_dim")
            if key in kwargs
        }
        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                last_hidden_for_action, state, encoder_attention_mask=backbone_attention_mask, **sampler_kwargs
            )
        if sampler_kwargs.get("rtc") is not None or getattr(getattr(self.action_model, "rtc", None), "enabled", False):
            pred_actions = pred_actions.float()
        return {"normalized_actions": pred_actions.detach().cpu().numpy()}


def build_policy(cfg) -> nn.Module:
    """Construct the policy selected by ``framework.policy_type``."""
    return get_policy_class(policy_type(cfg))(cfg)
