# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Exercise both RTC samplers and the loss through the actual DiT on CPU."""
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from posttrain.model.dit.rtc import RTCConfig, prepare_inference_prefix, sample_prefix_lengths
from posttrain.model.flow_matching_dit import DiTConfig, FlowmatchingActionHead
from posttrain.model.rtc import prefix_weights


def make_head(trained, action_dim=2):
    cfg = OmegaConf.create({"framework": {"action_model": {
        "action_model_type": "small", "hidden_size": 16, "state_dim": 3, "action_dim": action_dim,
        "future_action_window_size": 3, "action_horizon": 4, "num_inference_timesteps": 4,
        "num_target_vision_tokens": 2, "add_pos_embed": True, "max_seq_len": 16,
        "noise_beta_alpha": 1.5, "noise_beta_beta": 1., "noise_s": .999,
        "num_timestep_buckets": 1000, "use_action_head_stability": True,
        "rtc": {"enabled": trained, "max_prefix_length": 2},
        "diffusion_model_cfg": {"cross_attention_dim": 8, "output_dim": 8, "num_layers": 3,
            "dropout": 0., "final_dropout": False, "positional_embeddings": None,
            "interleave_self_attention": True, "norm_type": "ada_norm",
            "adaln_scale_tanh_max": 1., "adaln_shift_tanh_max": 1.},
    }}})
    geom = {"input_embedding_dim": 8, "attention_head_dim": 4, "num_attention_heads": 2}
    with patch.dict(DiTConfig, {"small": geom}):
        return FlowmatchingActionHead(cfg)


def test_mask_is_mode_specific_even_without_history():
    torch.manual_seed(19)
    head = make_head(False).eval()
    ctx = torch.randn(2, 5, 8)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]], dtype=torch.bool)
    noise = torch.randn(2, 4, 2)
    plain = head.predict_action(ctx, encoder_attention_mask=mask, initial_noise=noise)
    legacy = head.predict_action(ctx, encoder_attention_mask=mask, rtc_legacy=True, initial_noise=noise)
    assert not torch.equal(plain, legacy)
    ref = head.predict_action(ctx, initial_noise=noise)
    torch.testing.assert_close(legacy, ref, rtol=0, atol=0)


def test_guidance_changes_actions_inside_inference_mode_without_parameter_gradients():
    torch.manual_seed(20)
    head = make_head(False).eval()
    with torch.inference_mode():
        ctx, state = torch.randn(2, 5, 8), torch.randn(2, 1, 3)
        noise = torch.randn(2, 4, 2)
        previous = torch.randn_like(noise)
        base = head.predict_action(ctx, state, rtc_legacy=True, initial_noise=noise)
        guided = head.predict_action(ctx, state, rtc={"previous": previous,
            "weights": prefix_weights(1, 3, 4), "max_guidance_weight": 5.}, initial_noise=noise)
    assert not torch.allclose(base, guided)
    assert torch.isfinite(guided).all()
    assert all(p.grad is None for p in head.parameters())


def test_trained_prefix_is_exact_and_vlm_padding_invisible():
    torch.manual_seed(21)
    head = make_head(True).eval()
    ctx, prefix = torch.randn(2, 5, 8), torch.randn(2, 2, 2)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]], dtype=torch.bool)
    kwargs = dict(action_prefix=prefix, prefix_lengths=torch.tensor([2, 1]),
                  initial_noise=torch.randn(2, 4, 2), encoder_attention_mask=mask)
    output = head.predict_action(ctx, **kwargs)
    torch.testing.assert_close(output[0, :2], prefix[0], rtol=0, atol=0)
    torch.testing.assert_close(output[1, :1], prefix[1, :1], rtol=0, atol=0)
    ctx[~mask] += 100
    torch.testing.assert_close(output, head.predict_action(ctx, **kwargs), rtol=0, atol=0)


def test_grippers_match_empty_prefix_and_body_matches_trained_prefix():
    torch.manual_seed(23)
    head = make_head(True, action_dim=40).eval()
    ctx, state = torch.randn(2, 5, 8), torch.randn(2, 1, 3)
    sampling = dict(initial_noise=torch.randn(2, 4, 40),
                    encoder_attention_mask=torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]))
    history = dict(action_prefix=torch.randn(2, 2, 40), prefix_lengths=torch.tensor([2, 0]))
    trained = head.predict_action(ctx, state, **sampling, **history)
    empty = head.predict_action(ctx, state, **sampling)
    mixed = head.predict_action(ctx, state, **sampling, **history, empty_prefix_from_dim=38)
    assert not torch.allclose(trained[0, :, 38:], empty[0, :, 38:])
    torch.testing.assert_close(mixed[..., :38], trained[..., :38])
    torch.testing.assert_close(mixed[..., 38:], empty[..., 38:])


def test_trained_loss_skips_prefix_and_padded_tail():
    torch.manual_seed(22)
    head = make_head(True)
    def capture(module, args, output):
        output.retain_grad()
        predictions.append(output)
    predictions = []
    handle = head.action_decoder.register_forward_hook(capture)
    try:
        with patch("posttrain.model.flow_matching_dit.sample_prefix_lengths", return_value=torch.tensor([2, 0])):
            loss = head(torch.randn(2, 5, 8), torch.randn(2, 4, 2), torch.randn(2, 1, 3),
                        action_mask=torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0.]]))
        loss.backward()
    finally:
        handle.remove()
    valid_postfix = torch.tensor([[0, 0, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
    grads = predictions[0].grad[:, -4:]
    assert grads[~valid_postfix].count_nonzero() == 0
    assert grads[valid_postfix].abs().sum(-1).gt(0).all()
    assert head.last_rtc_metrics["rtc_supervision_weight_sum"] == 2


def test_prefix_caps_only_use_contiguous_valid_actions():
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 0]])
    actions = torch.zeros(4, 4, 2)
    with patch("torch.rand", return_value=torch.full((4,), 0.999)):
        lengths = sample_prefix_lengths(actions, mask[..., None].expand_as(actions), 3)
    assert lengths.tolist() == [3, 0, 0, 2]


def test_prefix_padding_and_invalid_lengths():
    cfg = RTCConfig(True, 2)
    actions = torch.zeros(1, 4, 2)
    prefix = torch.tensor([[[1., 2.], [float("nan"), 3.]]])
    padded, mask = prepare_inference_prefix(prefix, 1, actions, cfg)
    assert torch.isfinite(padded).all() and mask.tolist() == [[True, False, False, False]]
    for length in (-1, 2, 3, True, 1.5):
        with pytest.raises(ValueError):
            prepare_inference_prefix(prefix, length, actions, cfg)


def test_token_conditioning_matches_broadcast_scalar():
    head = make_head(True).eval()
    hidden, context = torch.randn(2, 7, 8), torch.randn(2, 5, 8)
    t = torch.tensor([2, 100])
    scalar = head.model(hidden, context, timestep=t)
    token = head.model(hidden, context, timestep=t[:, None].expand(-1, 7))
    torch.testing.assert_close(token, scalar)
    with pytest.raises(ValueError):
        head.model(hidden, context, timestep=t[:, None])


def test_clean_prefix_and_condition_timesteps():
    head = make_head(True)
    actions = torch.randn(2, 4, 2)
    ctx, state = torch.randn(2, 5, 8), torch.randn(2, 1, 3)
    with (patch("posttrain.model.flow_matching_dit.sample_prefix_lengths", return_value=torch.tensor([2, 0])),
          patch.object(head, "sample_time", return_value=torch.tensor([.25, .5])),
          patch.object(head.action_encoder, "forward", wraps=head.action_encoder.forward) as encoder,
          patch.object(head.model, "forward", wraps=head.model.forward) as dit):
        head(ctx, actions, state)
    noisy, steps = encoder.call_args.args
    torch.testing.assert_close(noisy[0, :2], actions[0, :2], rtol=0, atol=0)
    assert steps.tolist() == [[1000, 1000, 250, 250], [500] * 4]
    assert dit.call_args.kwargs["timestep"].tolist() == [[250] * 3 + steps[0].tolist(), [500] * 7]


def test_incompatible_sampler_arguments():
    ctx = torch.randn(1, 5, 8)
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_head(True).eval().predict_action(ctx, rtc={})
    with pytest.raises(ValueError, match="trained"):
        make_head(False).eval().predict_action(ctx, action_prefix=torch.ones(1, 1, 2))
    with pytest.raises(ValueError, match="leave at least one"):
        RTCConfig.from_config({"enabled": True, "max_prefix_length": 4}, 4)
