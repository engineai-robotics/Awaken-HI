import asyncio
from functools import partial

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from posttrain.model.checkpoint_bundle import RTCError
from posttrain.model.flow_matching_dit import DiTConfig, FlowmatchingActionHead
from posttrain.model.rtc import guidance_weight, guided_velocity, prefix_weights
from posttrain.server import (
    PolicyService, InferenceRTCPolicy, delay_steps, load_inference_policy, load_sync_policy, make_prefix,
)
from posttrain.server import msgpack_numpy
from posttrain.server.websocket_server import WebSocketPolicyServer, build_argparser


def test_guidance_algebra():
    torch.testing.assert_close(prefix_weights(1, 3, 4, "linear"), torch.tensor([1., 2/3, 1/3, 0.]))
    torch.testing.assert_close(prefix_weights(1, 3, 4, "ones"), torch.tensor([1., 1., 1., 0.]))
    torch.testing.assert_close(prefix_weights(1, 3, 4, "zeros"), torch.tensor([1., 0., 0., 0.]))
    assert guidance_weight(.5, 5) == 2 and guidance_weight(0., 5) == 5
    x = torch.ones(1, 2, 1)
    target = torch.tensor([[[4.], [float("nan")]]])
    # v(x)=2x, t=.5 gives denoised=2x and J=2I. The masked NaN is padding.
    result = guided_velocity(lambda t: 2*t, x, .5, target, torch.tensor([1., 0.]), 5)
    torch.testing.assert_close(result, torch.tensor([[[10.], [2.]]]))


def test_dit_vjp_sampling(monkeypatch):
    monkeypatch.setitem(DiTConfig, "tiny", {"input_embedding_dim": 8, "attention_head_dim": 4, "num_attention_heads": 2})
    cfg = OmegaConf.create({"framework": {"action_model": {
        "action_model_type": "tiny", "hidden_size": 16, "state_dim": 3, "action_dim": 2,
        "future_action_window_size": 3, "action_horizon": 4, "num_inference_timesteps": 2,
        "num_target_vision_tokens": 2, "add_pos_embed": True, "max_seq_len": 16,
        "noise_beta_alpha": 1.5, "noise_beta_beta": 1., "noise_s": .999, "num_timestep_buckets": 1000,
        "diffusion_model_cfg": {"cross_attention_dim": 8, "output_dim": 8, "num_layers": 2,
                                "dropout": 0., "final_dropout": False, "positional_embeddings": None},
    }}})
    torch.manual_seed(42)
    head = FlowmatchingActionHead(cfg).eval()
    with torch.inference_mode():
        vlm = torch.randn(2, 5, 8)
        state = torch.randn(2, 1, 3)
        noise = torch.randn(2, 4, 2)
        rtc = {"previous": torch.randn_like(noise), "weights": prefix_weights(1, 3, 4), "max_guidance_weight": 5.}
        plain = head.predict_action(vlm, state, initial_noise=noise, rtc_legacy=True)
        guided = head.predict_action(vlm, state, initial_noise=noise, rtc=rtc)
        assert guided.shape == noise.shape and torch.isfinite(guided).all() and not torch.equal(guided, plain)
        zero = dict(rtc, weights=torch.zeros(4))
        torch.testing.assert_close(head.predict_action(vlm, state, initial_noise=noise, rtc=zero), plain, rtol=0, atol=0)
    assert all(param.grad is None for param in head.parameters())


def test_public_api_prefix_and_recovery(checkpoint, model_loader, observation):
    policy = load_inference_policy(checkpoint, device="cpu", model_loader=model_loader)
    assert isinstance(policy, InferenceRTCPolicy)
    first = policy.infer(**observation)
    assert first["ready"] and first["reason"] == "bootstrap" and first["execute_from"] == 0
    d = delay_steps(.04, action_hz=30, horizon=4)
    prefix = make_prefix(first["actions"], 0, d, horizon=policy.horizon)
    assert d == 2 and prefix.shape == (4, 38)
    guided = policy.infer(**observation, prefix=prefix, delay=d)
    assert guided["ready"] and (guided["reason"], guided["execute_from"], guided["prefix_steps"]) == ("guided", 2, 4)
    for delay in (4, 5):
        recovered = policy.infer(**observation, prefix=prefix, delay=delay)
        assert (recovered["reason"], recovered["execute_from"], recovered["prefix_steps"]) == ("bootstrap", 0, 0)


@pytest.mark.parametrize("version", [1, 2])
def test_guided_websocket(version, checkpoint, model_loader, observation):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    assert build_argparser().parse_args(["--ckpt_path", str(checkpoint)]).port == 10101
    service = PolicyService(checkpoint, device="cpu", model_loader=model_loader, rtc_protocol_version=version)
    server = WebSocketPolicyServer(service, "127.0.0.1", 0)

    async def exchange():
        async with serve(server._handler, "127.0.0.1", 0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                packer = msgpack_numpy.Packer()
                metadata = msgpack_numpy.unpackb(await ws.recv())
                ids = {"model_instance_id": metadata["model_instance_id"], "session_id": "one"}

                async def rpc(kind, payload, request_id):
                    await ws.send(packer.pack({**ids, "__rpc__": kind, "request_id": request_id, "payload": payload}))
                    return msgpack_numpy.unpackb(await ws.recv())

                rtc = {"version": version, "previous_actions": np.empty((0, 38)), "delay_steps": 0,
                       "max_guidance_weight": 5.}
                if version == 2:
                    assert metadata["rtc"]["sampler_id"] == "flow_matching_vjp_v1"
                    reset = {"rtc_mode": "inference", "execution_mode": "async", "schema_id": metadata["rtc"]["schema_id"]}
                    assert (await rpc("reset", reset, "reset"))["ok"]
                    rtc["mode"] = "inference"
                first = (await rpc("infer", dict(observation, rtc=rtc), "first"))["data"]
                assert first["ready"] and not first["rtc"]["applied"]
                previous = first["actions"].copy()
                previous[:, 0] += .1
                rtc.update(previous_actions=previous, delay_steps=1)
                if version == 2:
                    bad = dict(rtc, delay_steps=len(previous))
                    reply = await rpc("infer", dict(observation, rtc=bad), "bad")
                    assert reply["error"]["code"] == "DELAY_OUT_OF_RANGE"
                result = (await rpc("infer", dict(observation, rtc=rtc), "guided"))["data"]
                assert result["rtc"]["applied"] and result["actions"].shape == (4, 38)
                assert not np.array_equal(result["actions"][:1], previous[:1])
                kwargs = service.policy.model.last_kwargs
                assert kwargs["rtc_legacy"] and kwargs["rtc"]["previous"].shape == (1, 4, 40)

    asyncio.run(exchange())


@pytest.mark.parametrize("loader", [
    PolicyService, partial(PolicyService, rtc_protocol_version=1), partial(PolicyService, rtc_protocol_version=2),
    load_sync_policy, load_inference_policy,
], ids=["plain", "v1", "v2", "sync", "inference"])
@pytest.mark.parametrize("source", ["config", "companion"])
def test_incomplete_declaration_rejected_before_deserialization(checkpoint, loader, source):
    if source == "companion":
        checkpoint.with_name(checkpoint.name + ".rtc.json").write_text('{"training_rtc":{"enabled":true}}')
    else:
        (checkpoint.parents[1] / "config.yaml").write_text("framework: {action_model: {rtc: {enabled: true}}}")
    checkpoint.write_bytes(b"invalid tensor archive")
    with pytest.raises(RTCError) as error:
        loader(checkpoint)
    if loader is PolicyService:
        assert error.value.code == "RTC_MODE_MISMATCH"
    else:
        expected = "RTC_METADATA_INVALID" if source == "companion" else "RTC_METADATA_INCOMPLETE"
        assert error.value.code == expected


def test_inference_loader_rejects_trained_weights(checkpoint):
    config = {
        "framework": {"action_model": {
            "rtc": {"enabled": True, "max_prefix_length": 2}, "action_dim": 40,
            "state_dim": 37, "future_action_window_size": 3,
        }},
        "rtc_contract": {"action_horizon": 4, "action_hz": 30, "external_action_dim": 38,
                         "state_dim": 37, "model_action_dim": 40, "action_mode": "abs",
                         "schema_id": "humanoid_abs38_v1", "quat_order": "wxyz",
                         "state_gripper_semantics": "left_then_right_absolute"},
        "rtc_metadata": {"method": "prefix_conditioning_v1", "sampler_id": "trained_prefix_cond_v1",
                         "supports_empty_prefix": True, "prefix_encoding": "local_root_q99_clip_v1"},
    }
    OmegaConf.save(OmegaConf.create(config), checkpoint.parents[1] / "config.yaml")
    with pytest.raises(RTCError) as error:
        load_inference_policy(checkpoint, device="cpu")
    assert error.value.code == "RTC_MODE_MISMATCH"
