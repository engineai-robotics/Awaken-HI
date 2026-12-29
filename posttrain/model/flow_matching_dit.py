# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [remove and add connector adapters to match starVLA].
# Action repeat is inspired by CogACT
# Further substantially modified and refactored by EngineAI.



from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
import transformers
from transformers.feature_extraction_utils import BatchFeature

from posttrain.model.dit.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from posttrain.model.dit.cross_attention import DiT, SelfAttentionTransformer
from posttrain.model.dit.attention_mask import prepare_vlm_attention_mask
from posttrain.model.dit.rtc import (
    RTCConfig, make_prefix_mask, prepare_inference_prefix, prepend_condition_timesteps,
    sample_prefix_lengths, token_timesteps,
)
from posttrain.model.rtc import guided_velocity
from posttrain.model.dit.state_dropout import StateConditionDropout

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss, use diffusers package will be simple

class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)



class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,) or (B, T) for token-level conditioning
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        elif timesteps.shape != (B, T):
            raise ValueError("Expected timesteps to have shape (B,) or (B,T)")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x



class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(transformers.PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    state_dropout_prob: float = field(
        default=0.0, metadata={"help": "Whole-state dropout probability at input and encoded-feature sites; 0 disables."}
    )
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-M": {"input_embedding_dim": 1024, "attention_head_dim": 64, "num_attention_heads": 16},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}

class FlowmatchingActionHead(nn.Module):
    supports_rtc = True
    supports_trained_rtc = True

    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.state_feature_dropout = StateConditionDropout(getattr(config, "state_dropout_prob", 0.0))
        self.hidden_size = config.hidden_size
        self.full_config = full_config
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]
        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.future_action_window_size + 1
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = MLP(
            input_dim=config.state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        ) if config.state_dim else None

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        self.rtc = RTCConfig.from_config(getattr(config, "rtc", None), self.action_horizon)
        self.last_rtc_metrics = None
        # Optional fp32 stability path for the action head (config-gated, default off).
        self.use_stability_fixes = bool(getattr(config, "use_action_head_stability", False))
        self.last_forward_diagnostics = None

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)


    def forward(self, vl_embs: torch.Tensor, actions: torch.Tensor, state: torch.Tensor = None, encoder_attention_mask=None, action_mask: torch.Tensor = None):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, future_action_window_size, D_action)
        encoder_attention_mask: optional HF token-validity mask, shape (B, seq_length),
            with 1/True for visible VLM tokens and 0/False for padding.
        action_mask: optional per-timestep validity mask, shape (B, T) or
            (B, T, D_action). 1.0 marks real supervised steps, 0.0 marks synthetic
            tail/front padding that must be excluded from the flow-matching loss.
        """
        device = vl_embs.device
        encoder_attention_mask = prepare_vlm_attention_mask(encoder_attention_mask, vl_embs)

        # Stability path runs the flow-matching math in fp32 and casts DiT
        # inputs to the module weight dtype; default path keeps input dtype.
        sample_dtype = torch.float32 if self.use_stability_fixes else actions.dtype
        if self.use_stability_fixes:
            actions = actions.float()
            compute_dtype = self.action_encoder.layer1.weight.dtype
        else:
            compute_dtype = None

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=sample_dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=sample_dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        global_timesteps = t_discretized
        if self.rtc.enabled:
            lengths = sample_prefix_lengths(actions, action_mask, self.rtc.max_prefix_length)
            prefix_mask = make_prefix_mask(lengths, actions.shape[1])
            noisy_trajectory = torch.where(prefix_mask[..., None], actions, noisy_trajectory)
            t_discretized = token_timesteps(global_timesteps, prefix_mask, self.num_timestep_buckets)
            postfix_mask = ~prefix_mask
            if action_mask is None:
                action_mask = postfix_mask
            elif action_mask.ndim == 3:
                action_mask = action_mask * postfix_mask[..., None]
            else:
                action_mask = action_mask * postfix_mask
            self.last_rtc_metrics = {
                "rtc_prefix_length_mean": lengths.float().mean().detach(),
                "rtc_prefix_length_max": lengths.max().detach(),
                "rtc_supervision_weight_sum": action_mask.sum().detach(),
            }
        noisy_input = noisy_trajectory.to(compute_dtype) if compute_dtype is not None else noisy_trajectory
        action_features = self.action_encoder(noisy_input, t_discretized)


        # embed state
        if state is not None:
            state_input = state.to(compute_dtype) if compute_dtype is not None else state
            state_features = self.state_encoder(state_input)
            # Independently mask the full embedding (including encoder bias),
            # per repeated diffusion sample. predict_action() keeps clean state.
            state_features = self.state_feature_dropout(state_features)
        else:
            state_features = None


        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
            if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

        dit_timesteps = (
            prepend_condition_timesteps(t_discretized, global_timesteps,
                                        sa_embs.shape[1] - actions.shape[1])
            if self.rtc.enabled else t_discretized
        )
        # Join VLM features with state and action embedding along sequence dimension.
        encoder_hidden_states = vl_embs.to(compute_dtype) if compute_dtype is not None else vl_embs
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            timestep=dit_timesteps,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        if self.use_stability_fixes:
            loss = self._flow_matching_loss(pred_actions.float(), velocity, action_mask)
            if not torch.isfinite(loss):
                with torch.no_grad():
                    self.last_forward_diagnostics = {
                        "pred_actions_finite": float(torch.isfinite(pred_actions).all().item()),
                        "velocity_finite": float(torch.isfinite(velocity).all().item()),
                        "pred_actions_max_abs": float(torch.nan_to_num(pred_actions.detach().float()).abs().max().item()),
                        "velocity_max_abs": float(torch.nan_to_num(velocity.detach().float()).abs().max().item()),
                    }
            else:
                self.last_forward_diagnostics = None
        else:
            loss = self._flow_matching_loss(pred_actions, velocity, action_mask)
        return loss

    @staticmethod
    def _flow_matching_loss(
        pred_actions: torch.Tensor,
        velocity: torch.Tensor,
        action_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Flow-matching velocity MSE with optional per-timestep masking.

        ``action_mask`` may be ``(B, T)`` (broadcast across the action dim) or
        ``(B, T, D)``. Masked (padded) elements are excluded via a weighted mean
        ``sum(err**2 * mask) / sum(mask)``; when the mask is absent the reduction
        is the original unweighted mean over the full chunk.
        """
        per_elem = (pred_actions - velocity) ** 2
        if action_mask is None:
            return per_elem.mean()
        mask = action_mask.to(per_elem.dtype)
        if mask.dim() == per_elem.dim() - 1:
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(per_elem)
        denom = mask.sum().clamp_min(1.0)
        return (per_elem * mask).sum() / denom

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        *,
        rtc=None,
        initial_noise=None,
        rtc_legacy=False,
        action_prefix=None,
        prefix_lengths=None,
        empty_prefix_from_dim: int | None = None,
    ) -> torch.Tensor:
        """Denoise actions with either VJP guidance or a clean trained prefix."""
        if empty_prefix_from_dim is not None and (
            action_prefix is None or type(empty_prefix_from_dim) is not int
            or not 0 < empty_prefix_from_dim < self.config.action_dim
        ):
            raise ValueError("empty_prefix_from_dim requires an action prefix and an interior action index")
        if rtc is not None and (self.rtc.enabled or action_prefix is not None or prefix_lengths is not None):
            raise ValueError("VJP RTC and trained prefix conditioning are mutually exclusive")
        if self.rtc.enabled:
            vl_embs = vl_embs.to(dtype=self.dtype)
            state = state.to(dtype=self.dtype) if state is not None else None
            encoder_attention_mask = prepare_vlm_attention_mask(encoder_attention_mask, vl_embs)
        elif rtc_legacy or rtc is not None:
            # Ordinary post inference masks padding; the legacy RTC service never did.
            encoder_attention_mask = None
        else:
            encoder_attention_mask = prepare_vlm_attention_mask(encoder_attention_mask, vl_embs)
        if rtc is not None:
            if self.training:
                raise ValueError("RTC requires eval mode")
            if torch.is_inference_mode_enabled():
                # VLM features were computed once under inference_mode; clone them
                # here so action-only VJP can save conditioning for backward.
                with torch.inference_mode(False), torch.no_grad():
                    return self.predict_action(
                        vl_embs.detach().to(dtype=self.dtype).clone(),
                        state.detach().to(dtype=self.dtype).clone() if state is not None else None,
                        rtc=rtc, initial_noise=(initial_noise.detach().clone() if torch.is_tensor(initial_noise) else initial_noise),
                    )
            vl_embs = vl_embs.detach().to(dtype=self.dtype)
            state = state.detach().to(dtype=self.dtype) if state is not None else None
            previous = torch.as_tensor(rtc["previous"], device=vl_embs.device, dtype=vl_embs.dtype).detach().clone()
            weights = torch.as_tensor(rtc["weights"], device=vl_embs.device, dtype=vl_embs.dtype).detach().clone()
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn( # yes, here make sure action_horizon align with data loader? or share from clinet?
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        if initial_noise is not None:
            supplied = torch.as_tensor(initial_noise, device=device, dtype=vl_embs.dtype)
            if supplied.shape != actions.shape or not torch.isfinite(supplied).all():
                raise ValueError("initial_noise must be finite with shape (B,H,D)")
            actions = supplied.clone()
        prefix, prefix_mask = prepare_inference_prefix(action_prefix, prefix_lengths, actions, self.rtc)
        if self.config.action_horizon != self.action_horizon or self.num_inference_timesteps <= 0:
            raise ValueError("Sampler requires consistent horizon and positive denoising steps")
        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self.state_encoder(state) if state is not None else None
        if empty_prefix_from_dim is not None:
            # Same observation and noise, two histories. The second half of the
            # batch denoises with an empty prefix at every action step.
            actions = torch.cat((actions, actions), dim=0)
            prefix = torch.cat((prefix, prefix), dim=0)
            prefix_mask = torch.cat((prefix_mask, torch.zeros_like(prefix_mask)), dim=0)
            vl_embs = torch.cat((vl_embs, vl_embs), dim=0)
            if state_features is not None:
                state_features = torch.cat((state_features, state_features), dim=0)
            if encoder_attention_mask is not None:
                encoder_attention_mask = torch.cat((encoder_attention_mask, encoder_attention_mask), dim=0)
            batch_size = actions.shape[0]

        if self.rtc.enabled and prefix_mask is None:
            prefix_mask = torch.zeros(actions.shape[:2], device=device, dtype=torch.bool)

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            global_timesteps = timesteps_tensor
            if self.rtc.enabled:
                timesteps_tensor = token_timesteps(global_timesteps, prefix_mask, self.num_timestep_buckets)
                if prefix is not None:
                    actions = torch.where(prefix_mask[..., None], prefix, actions)

            def velocity_fn(action_input):
                action_features = self.action_encoder(action_input, timesteps_tensor)
                # Maybe add position embedding.
                if self.config.add_pos_embed:
                    pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                    pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                    action_features = action_features + pos_embs

                # Join vision, language, state and action embedding along sequence dimension.
                future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
                    if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

                dit_timesteps = (
                    prepend_condition_timesteps(timesteps_tensor, global_timesteps,
                                                sa_embs.shape[1] - actions.shape[1])
                    if self.rtc.enabled else timesteps_tensor
                )
                # Run model forward.
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embs,
                    timestep=dit_timesteps,
                    encoder_attention_mask=encoder_attention_mask,
                )
                pred = self.action_decoder(model_output)

                return pred[:, -self.action_horizon :]

            if rtc is None:
                pred_velocity = velocity_fn(actions)
            else:
                pred_velocity = guided_velocity(
                    velocity_fn, actions, t_cont, previous, weights,
                    rtc["max_guidance_weight"],
                )

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
            if prefix is not None:
                actions = torch.where(prefix_mask[..., None], prefix, actions)
        if empty_prefix_from_dim is not None:
            conditioned, unconditioned = actions.chunk(2, dim=0)
            return torch.cat((conditioned[..., :empty_prefix_from_dim],
                              unconditioned[..., empty_prefix_from_dim:]), dim=-1)
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
