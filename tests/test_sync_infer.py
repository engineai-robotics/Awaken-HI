import json

import numpy as np
import pytest
from omegaconf import OmegaConf

from posttrain.model.checkpoint_bundle import RTCError, load_checkpoint_bundle
from posttrain.model.flow_matching_dit import FlowmatchingActionHead
from posttrain.server import PolicyService, SyncPolicy, load_sync_policy, ready_for_next
from posttrain.server.model_loading import load_model, load_vla_model


def test_sync_policy(checkpoint, model_loader, observation):
    policy = load_sync_policy(checkpoint, device="cpu", model_loader=model_loader, action_count=2)
    assert isinstance(policy, SyncPolicy)
    response = policy.infer(**observation)
    assert response["ready"] and response["actions"].shape == (2, 38)
    assert response["reason"] == "sync" and response["prefix_steps"] == response["execute_from"] == 0
    assert not ready_for_next(1, response["actions"])
    assert ready_for_next(2, response["actions"])
    assert policy.infer(**observation, action_count=-1)["actions"].shape == (4, 38)


def test_v2_off_session(checkpoint, model_loader, observation):
    service = PolicyService(checkpoint, device="cpu", model_loader=model_loader, rtc_protocol_version=2)
    meta = service.get_metadata()
    ids = {"request_id": "a", "model_instance_id": meta["model_instance_id"], "session_id": "one"}
    infer = {**ids, "__rpc__": "infer", "payload": observation}
    assert service(infer)["error"]["code"] == "SESSION_MISMATCH"
    payload = {"rtc_mode": "off", "execution_mode": "sync", "off_reason": "sync",
               "schema_id": meta["rtc"]["schema_id"]}
    reset = {**ids, "__rpc__": "reset", "payload": payload}
    assert service(reset)["data"]["accepted_mode"] == "off"
    result = service(infer)["data"]
    assert result["rtc"]["reason"] == "sync" and result["actions_start_step"] == 0
    np.testing.assert_array_equal(result["actions"][:, 3], 1)
    assert service(dict(infer, payload=dict(observation, rtc={})))["error"]["code"] == "RTC_MODE_MISMATCH"
    assert service(dict(reset, payload=dict(payload, rtc_mode="unsupported")))["error"]["code"] == "RTC_MODE_MISMATCH"
    user_off = dict(payload, off_reason="user_disabled")
    assert service(dict(reset, session_id="manual", payload=user_off))["data"]["off_reason"] == "user_disabled"
    assert service(dict(infer, session_id="manual"))["data"]["rtc"]["reason"] == "user_disabled"
    async_off = dict(payload, execution_mode="async", off_reason="user_disabled")
    assert service(dict(reset, session_id="two", payload=async_off))["data"]["off_reason"] == "user_disabled"


def test_invalid_protocol_or_sync_mode(checkpoint, model_loader):
    with pytest.raises(RTCError) as error:
        PolicyService(checkpoint, device="cpu", rtc_protocol_version=3)
    assert error.value.code == "RTC_MODE_MISMATCH"
    service = PolicyService(checkpoint, device="cpu", model_loader=model_loader, rtc_protocol_version=2)
    meta = service.get_metadata()
    reply = service({"__rpc__": "reset", "request_id": "1", "session_id": "s",
                     "model_instance_id": meta["model_instance_id"], "payload": {
                         "rtc_mode": "inference", "execution_mode": "sync", "schema_id": meta["rtc"]["schema_id"]}})
    assert reply["error"]["code"] == "RTC_MODE_MISMATCH"


@pytest.mark.parametrize("marker", ["config", "sidecar", "malformed", "ambiguous"])
def test_checkpoint_guard(checkpoint, marker):
    if marker == "config":
        (checkpoint.parents[1] / "config.yaml").write_text("framework: {action_model: {rtc: {enabled: true}}}")
    else:
        data = {"sidecar": '{"training_rtc": {"enabled": true}}', "malformed": "{", "ambiguous": "{}"}
        checkpoint.with_name(checkpoint.name + ".rtc.json").write_text(data[marker])
    checkpoint.write_bytes(b"must reject before deserialization")
    for load in (load_checkpoint_bundle, load_model, load_sync_policy, PolicyService):
        with pytest.raises(RTCError) as error:
            load(checkpoint)
        assert error.value.code == "RTC_MODE_MISMATCH"
        assert str(error.value) == "Training-time RTC checkpoints are not supported"


def test_head_guard():
    cfg = OmegaConf.create({"framework": {"action_model": {"rtc": {"enabled": True}}}})
    with pytest.raises(ValueError, match="Training-time RTC is not supported"):
        FlowmatchingActionHead(cfg)


@pytest.mark.parametrize("rtc", [False, True])
def test_lora_base_guard(checkpoint, tmp_path, rtc):
    base = tmp_path / "base" / "checkpoints" / "base.pt"
    base.parent.mkdir(parents=True)
    base.touch()
    base.with_name(base.name + ".rtc.json").write_text(json.dumps({"training_rtc": {"enabled": True}}))
    with pytest.raises(RTCError) as error:
        load_vla_model(checkpoint, base_ckpt=base, force_lora=True, rtc=rtc)
    assert error.value.code == "RTC_MODE_MISMATCH"


def test_lora_stats_fallback(checkpoint, tmp_path):
    stats = tmp_path / "base-statistics.json"
    (checkpoint.parents[1] / "dataset_statistics.json").rename(stats)
    bundle = load_checkpoint_bundle(checkpoint, is_lora=True, legacy_normalization_path=stats)
    assert bundle.normalization_path == stats and bundle.selected_mode == "inference"
    assert "robot" in bundle.norm_stats
