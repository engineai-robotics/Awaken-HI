# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Exercise RTC mode selection, session ownership and prefix handling at the public service boundary."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from posttrain.model.checkpoint_bundle import RTCError
from posttrain.server import TrainedRTCPolicy, load_sync_policy, load_trained_policy, msgpack_numpy
from posttrain.server import trained_rtc
from posttrain.server.service import PolicyService


class Model(torch.nn.Module):
    def __init__(self, bundle):
        super().__init__()
        self.action_model = SimpleNamespace(
            supports_rtc=True, supports_trained_rtc=True, action_horizon=50,
            rtc=SimpleNamespace(enabled=bundle.selected_mode == "trained", max_prefix_length=10),
        )
        self.calls = []

    def predict_action(self, examples, **kwargs):
        self.calls.append(kwargs)
        output = np.zeros((1, 50, 40), np.float32)
        output[..., 3:9] = [1, 0, 0, 0, 1, 0]
        return {"normalized_actions": output}


def make_checkpoint(tmp_path, *, trained=True):
    checkpoint = tmp_path / "checkpoints" / "sample.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    torch.save({"unused": torch.zeros(1)}, checkpoint)
    config = {
        "framework": {"action_model": {"rtc": {"enabled": trained, "max_prefix_length": 10},
                      "action_dim": 40, "state_dim": 37, "future_action_window_size": 49}},
        "datasets": {"vla_data": {"action_mode": "abs"}},
        "rtc_contract": {"state_gripper_semantics": "left,right", "schema_id": "humanoid_abs38_v1",
                         "action_horizon": 50, "action_hz": 30, "external_action_dim": 38,
                         "model_action_dim": 40, "state_dim": 37, "action_mode": "abs", "quat_order": "wxyz"},
    }
    if trained:
        config["rtc_metadata"] = dict(method="prefix_conditioning_v1", sampler_id="trained_prefix_cond_v1",
                                      supports_empty_prefix=True, prefix_encoding="local_root_q99_clip_v1")
    OmegaConf.save(OmegaConf.create(config), tmp_path / "config.yaml")
    stats = {"q01": [-1.] * 38, "q99": [1.] * 38}
    (tmp_path / "dataset_statistics.json").write_text(json.dumps({"robot": {"state": stats, "action": stats}}))

    def load(path, *, state_dict, bundle):
        assert Path(path) == checkpoint and "unused" in state_dict
        return Model(bundle)

    return checkpoint, load


def build_service(tmp_path, *, trained=True, version=2):
    checkpoint, load = make_checkpoint(tmp_path, trained=trained)
    return PolicyService(str(checkpoint), rtc_protocol_version=version,
                          model_loader=load, device="cpu", use_bf16=False)


def observation():
    state = np.zeros(38, np.float32)
    state[3] = 1
    return {"state": state, "image": np.zeros((4, 4, 3), np.uint8)}


def request(svc, kind, payload, *, sid="s"):
    return {"__rpc__": kind, "session_id": sid, "request_id": "r",
            "model_instance_id": svc.get_metadata()["model_instance_id"], "payload": payload}


def reset(svc, mode):
    return request(svc, "reset", {"rtc_mode": mode, "execution_mode": "async",
                                   "schema_id": svc.get_metadata()["rtc"]["schema_id"]})


def infer(svc, mode, prefix, delay):
    return request(svc, "infer", dict(observation(), rtc={"version": 2, "mode": mode,
                         "delay_steps": delay, "previous_actions": prefix}))


@pytest.mark.parametrize("mode", ["trained", "inference"])
def test_v2_bundle_to_model_and_decoded_chunk(tmp_path, mode):
    svc = build_service(tmp_path, trained=mode == "trained")
    assert svc.get_metadata()["rtc"]["selected_mode"] == mode
    assert svc.handle(reset(svc, mode))["ok"]
    first = infer(svc, mode, np.empty((0, 38), np.float32), 0)
    invalid = dict(first, payload=dict(first["payload"], state=np.zeros(38)))
    assert not svc.handle(invalid)["data"]["ready"]
    assert svc.handle(first)["data"]["rtc"]["reason"] == "bootstrap"
    assert svc.handle(first)["error"]["code"] == "INVALID_PREFIX"
    assert svc.handle(reset(svc, mode))["ok"]  # same reset must not restart bootstrap
    prefix = np.broadcast_to(observation()["state"], (2, 38)).copy()
    prefix[:, 1] = 9.  # normalized history clips, executable committed commands stay exact
    prefix[:, -2:] = [[1, 0], [0, 1]]
    result = svc.handle(infer(svc, mode, prefix, 2 if mode == "trained" else 1))["data"]
    assert result["rtc"]["applied"] and result["rtc"]["clip_count"] > 0
    assert result["actions_start_step"] == 0 and result["actions"].shape == (50, 38)
    calls = svc.policy.model.calls
    if mode == "trained":
        assert calls[0]["prefix_lengths"] == 0 and calls[1]["prefix_lengths"] == 2
        assert "empty_prefix_from_dim" not in calls[0]
        assert calls[1]["empty_prefix_from_dim"] == 38
        assert calls[1]["action_prefix"].shape == (1, 2, 40)
        np.testing.assert_array_equal(result["actions"][:2], prefix)
        off = request(svc, "reset", {"rtc_mode": "off", "off_reason": "sync", "execution_mode": "sync",
                                    "schema_id": svc.get_metadata()["rtc"]["schema_id"]}, sid="sync")
        assert svc.handle(off)["ok"]
        assert svc.handle(request(svc, "infer", observation(), sid="sync"))["ok"]
        assert calls[-1]["prefix_lengths"] == 0
        assert "empty_prefix_from_dim" not in calls[-1]
    else:
        assert calls[0] == {"rtc_legacy": True}
        assert calls[1]["rtc_legacy"] and calls[1]["rtc"]["previous"].shape == (1, 50, 40)


def test_v1_guided_request_id_and_trained_rejection(tmp_path):
    with pytest.raises(RTCError) as exc:
        build_service(tmp_path, version=1)
    assert exc.value.code == "RTC_MODE_MISMATCH"
    svc = build_service(tmp_path, trained=False, version=1)
    payload = dict(observation(), rtc={"version": 1, "delay_steps": 0, "previous_actions": [],
                                      "max_guidance_weight": 5})
    assert not svc.handle({"__rpc__": "infer", "payload": payload})["ok"]
    data = svc.handle({"__rpc__": "infer", "request_id": "outer", "payload": payload})["data"]
    assert data["request_id"] == "outer" and data["rtc"]["reason"] == "disabled_no_history"
    assert svc.policy.model.calls[-1] == {"rtc_legacy": True}


def test_concurrent_caller_busy_and_disconnect_releases_owner(tmp_path):
    svc = build_service(tmp_path)
    owner, other = object(), object()
    assert svc.handle_v2(reset(svc, "trained"), owner)["ok"]
    assert svc.handle_v2(reset(svc, "trained"), other)["error"]["code"] == "SESSION_IN_USE"
    start, release = threading.Event(), threading.Event()
    original = svc.policy.model.predict_action

    def predict(*args, **kwargs):
        start.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    svc.policy.model.predict_action = predict
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(svc.handle_v2, infer(svc, "trained", np.empty((0, 38), np.float32), 0), owner)
        try:
            assert start.wait(5)
            assert svc.handle_v2(reset(svc, "trained"), other)["error"]["code"] == "BUSY"
            assert svc.handle_v2({"__rpc__": "ping"}, other)["ok"]
        finally:
            release.set()
        assert future.result(timeout=5)["ok"]
    svc.disconnect(owner)
    assert svc.handle_v2(reset(svc, "trained"), other)["ok"]


def test_v2_websocket_roundtrip_and_owner_disconnect(tmp_path):
    from websockets.asyncio import server as websockets
    from websockets.asyncio.client import connect
    from posttrain.server.websocket_server import WebSocketPolicyServer

    svc = build_service(tmp_path)
    server = WebSocketPolicyServer(svc, "127.0.0.1", 0)
    packer = msgpack_numpy.Packer()
    entered, release = threading.Event(), threading.Event()
    original = svc.policy.model.predict_action

    def predict(*args, **kwargs):
        entered.set()
        assert release.wait(8)
        return original(*args, **kwargs)

    svc.policy.model.predict_action = predict

    async def rpc(ws, msg):
        await ws.send(packer.pack(msg))
        return msgpack_numpy.unpackb(await ws.recv())

    async def scenario():
        try:
            listener = await websockets.serve(server._handler, "127.0.0.1", 0)
        except PermissionError:
            pytest.skip("test needs local loopback sockets")
        async with listener:
            uri = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
            async with connect(uri) as other, connect(uri) as owner:
                metadata = msgpack_numpy.unpackb(await owner.recv())
                assert msgpack_numpy.unpackb(await other.recv()) == metadata == svc.get_metadata()
                ack = await rpc(owner, reset(svc, "trained"))
                assert ack["data"]["accepted_mode"] == "trained"
                assert (await rpc(other, reset(svc, "trained")))["error"]["code"] == "SESSION_IN_USE"
                bootstrap = infer(svc, "trained", np.empty((0, 38), np.float32), 0)
                await owner.send(packer.pack(bootstrap))
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    assert (await rpc(other, {"__rpc__": "metadata"}))["data"] == metadata
                    assert (await rpc(other, reset(svc, "trained")))["error"]["code"] == "BUSY"
                finally:
                    release.set()
                reply = msgpack_numpy.unpackb(await owner.recv())
                assert reply["data"]["actions"].shape == (50, 38)
                prefix = reply["data"]["actions"][:2].copy()
                prefix[:, -2:] = [[0, 1], [1, 0]]
                second = await rpc(owner, infer(svc, "trained", prefix, 2))
                assert second["data"]["rtc"]["prefix_steps"] == 2
                np.testing.assert_array_equal(second["data"]["actions"][:2], prefix)
                await owner.close()
                for _ in range(100):
                    fresh = await rpc(other, reset(svc, "trained"))
                    if fresh["ok"]:
                        break
                    assert fresh["error"]["code"] == "SESSION_IN_USE"
                    await asyncio.sleep(.01)
                assert fresh["ok"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=15))


def test_ordinary_service_rejects_trained_or_missing_indexed_contract_before_reading_weights(tmp_path):
    from posttrain.server.model_loading import load_vla_model

    checkpoint = tmp_path / "checkpoints" / "sample.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"no model load should be attempted")
    cfg = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"framework": {"action_model": {"rtc": {"enabled": True}}}}), cfg)
    with pytest.raises(RTCError) as error:
        load_vla_model(checkpoint)
    assert error.value.code == "RTC_MODE_MISMATCH"
    (checkpoint.parent / "rtc_bundle_index.json").write_text(json.dumps({"checkpoints": {checkpoint.name: "id"}}))
    with pytest.raises(RTCError) as error:
        load_vla_model(checkpoint)
    assert error.value.code == "RTC_METADATA_INCOMPLETE"


def test_public_trained_policy_and_overrun_recovery(tmp_path):
    path, load = make_checkpoint(tmp_path)
    policy = load_trained_policy(path, device="cpu", model_loader=load)
    assert isinstance(policy, TrainedRTCPolicy)
    assert policy.action_horizon == policy.horizon == 50
    assert policy.schema_id == "humanoid_abs38_v1" and policy.max_prefix_steps == 10
    assert policy.make_prefix(None, 0, 0) is None
    calls = policy._policy.model.calls
    invalid = policy.infer(**dict(observation(), state=np.zeros(38)))
    assert not invalid["ready"] and not calls
    first = policy.infer(**observation())
    assert (first["reason"], first["execute_from"], first["prefix_steps"]) == ("bootstrap", 0, 0)
    assert calls[-1]["action_prefix"].shape == (1, 0, 40)
    delay = policy.delay_steps(.04)
    assert delay == 2
    first["actions"][3:5, 1] = [1.5, 3.]
    prefix = policy.make_prefix(first["actions"], 3, delay)
    first["actions"][3:5, 1] = 0
    second = policy.infer(**observation(), prefix=prefix, delay=delay)
    assert (second["reason"], second["execute_from"], second["prefix_steps"]) == ("prefix_conditioned", 2, 2)
    np.testing.assert_array_equal(second["actions"][:2, 1], [1.5, 3.])
    assert calls[-1]["empty_prefix_from_dim"] == 38
    assert policy.delay_steps(.35) == 11
    recovered = policy.infer(**observation(), delay=11, prefix=prefix)
    assert (recovered["reason"], recovered["execute_from"], recovered["prefix_steps"]) == (
        "delay_exceeds_trained_max", 0, 0,
    )
    assert calls[-1]["prefix_lengths"] == 0 and "empty_prefix_from_dim" not in calls[-1]
    assert policy.infer(**observation(), prefix=prefix, delay=delay)["ready"]
    sync = load_sync_policy(path, device="cpu", model_loader=load)
    assert sync.infer(**observation())["reason"] == "sync"


def test_trained_policy_rejects_ordinary_weights_and_v1(checkpoint):
    for kwargs in ({}, {"rtc_protocol_version": 1}):
        with pytest.raises(RTCError) as exc:
            trained_rtc.load_policy(checkpoint, device="cpu", **kwargs)
        assert exc.value.code == "RTC_MODE_MISMATCH"


def test_trained_policy_forwards_backbone_options(tmp_path, monkeypatch):
    path, load = make_checkpoint(tmp_path)
    seen = {}

    def loader(path, *, bundle, state_dict, **kwargs):
        seen.update(kwargs)
        return load(path, bundle=bundle, state_dict=state_dict)

    monkeypatch.setattr(trained_rtc, "load_model", loader)
    policy = trained_rtc.load_policy(path, device="cpu", base_vlm="/local/vlm", attn_implementation="sdpa")
    assert policy.infer(**observation())["ready"]
    from examples.trained_rtc_infer import run
    assert run(str(path), "pick", "cpu", "/local/vlm", "sdpa") == 0
    assert seen == {"base_vlm": "/local/vlm", "overrides": ["framework.qwenvl.attn_implementation=sdpa"]}
    with pytest.raises(ValueError, match="model_loader"):
        trained_rtc.load_policy(path, device="cpu", model_loader=load, attn_implementation="sdpa")


def test_trained_input_validation(tmp_path):
    path, load = make_checkpoint(tmp_path)
    policy = trained_rtc.load_policy(path, device="cpu", model_loader=load)
    actions = policy.infer(**observation())["actions"]
    for delay, prefix in [(True, None), (-1, None), (0, actions), (2, None),
                          (2, actions[:3]), (2, np.full((2, 38), np.nan))]:
        with pytest.raises(ValueError):
            policy.infer(**observation(), delay=delay, prefix=prefix)
    for anchor, delay in ((-1, 2), (1.25, 2), (49, 2), (0, 11)):
        with pytest.raises(ValueError):
            policy.make_prefix(actions, anchor, delay)
    for latency in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            policy.delay_steps(latency)


def test_trained_wire_contract_rejects_guidance_and_overruns(tmp_path):
    svc = build_service(tmp_path)
    meta = svc.get_metadata()
    assert meta["env"] == "humanoid_vla" and meta["rtc"]["sampler_id"] == "trained_prefix_cond_v1"
    assert svc(reset(svc, "inference"))["error"]["code"] == "RTC_MODE_MISMATCH"
    assert svc(reset(svc, "trained"))["ok"]
    first = svc(infer(svc, "trained", np.empty((0, 38)), 0))["data"]["actions"]
    for length, delay in ((2, 1), (11, 11)):
        bad = infer(svc, "trained", first[:length], delay)
        assert svc(bad)["error"]["code"] == "DELAY_OUT_OF_RANGE"
    bad = infer(svc, "trained", first[:1], 1)
    bad["payload"]["rtc"]["max_guidance_weight"] = 1.
    assert svc(bad)["error"]["code"] == "RTC_MODE_MISMATCH"
    assert svc(infer(svc, "trained", first[:10], 10))["ok"]
