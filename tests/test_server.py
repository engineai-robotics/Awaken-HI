"""Protocol, coordinate and loader tests for the inference server.

These cover everything that does not need real weights: the sim<->model
bridge, q99 (de)normalization, the RPC envelope, the msgpack codec, the
LoRA merge math and run-config resolution. Numerical parity with a released
checkpoint is checked separately by ``scripts/server_parity_check.py``.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from posttrain.server import msgpack_numpy  # noqa: E402
from posttrain.server import model_loading  # noqa: E402
from posttrain.server.humanoid_policy import (  # noqa: E402
    ACTION_HORIZON,
    MODEL_ACTION_DIM,
    MODEL_ACTION_LAYOUT,
    MODEL_STATE_DIM,
    RIGHT_SHOULDER_PITCH_DOF_INDEX,
    SIM_ACTION_LAYOUT,
    SIM_STATE_DIM,
    HumanoidPolicy,
    _LiveLogger,
)
from posttrain.server.inference_dump import InferenceDumper  # noqa: E402
from posttrain.server.norm_stats import (  # noqa: E402
    check_unnorm_key,
    merge_peft_lora_state_dict,
    state_dict_has_lora,
)
from posttrain.server.service import ENV_NAME, PolicyService, build_metadata  # noqa: E402
from posttrain.server.transforms import (  # noqa: E402
    decode_local_root,
    encode_local_rotation,
    yaw_aligned_frame,
    quat_wxyz_to_mat,
    rot6d_to_mat,
    rotmat_to_6d,
    rotmat_to_quat_wxyz,
)

NORM_KEY = "new_embodiment"
# Identity q99 params: normalize(x) == x on masked dims, so the tests isolate
# the layout remap and the coordinate math from the stats values.
IDENTITY_STATS = {"q01": [-1.0] * 38, "q99": [1.0] * 38}


def _identity_policy(right_shoulder: str = "model", quat_order: str = "wxyz", model=None):
    """A HumanoidPolicy with identity norm params and no weights loaded."""
    policy = HumanoidPolicy.__new__(HumanoidPolicy)
    policy.quat_order = quat_order
    policy.right_shoulder_pitch_coords = right_shoulder
    policy.sim_action_layout = SIM_ACTION_LAYOUT
    policy.model_action_layout = MODEL_ACTION_LAYOUT
    policy.norm_key = NORM_KEY
    policy.used_lora = False
    policy.device = "cpu"
    policy.model = model
    policy._dumper = None
    policy._live = None
    policy._build_norm_params(IDENTITY_STATS, IDENTITY_STATS)
    return policy


def _sim_state(dof=None, grip=(0.1, 0.2), pos=(0.12, -0.05, 1.01)) -> np.ndarray:
    state = np.zeros(SIM_STATE_DIM, dtype=np.float32)
    state[0:3] = pos
    state[3] = 1.0  # unit wxyz quaternion
    state[7:36] = np.linspace(-0.2, 0.2, 29) if dof is None else dof
    state[36:38] = grip
    return state


class _FakeModel:
    """Stands in for the policy: echoes a fixed normalized action chunk."""

    def __init__(self, normalized_actions):
        self.normalized_actions = normalized_actions
        self.seen = []

    def predict_action(self, examples):
        self.seen.append(examples)
        return {"normalized_actions": self.normalized_actions}


class TransformTests(unittest.TestCase):
    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(0)
        quat = rng.normal(size=(16, 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        quat *= np.where(quat[:, 0:1] < 0.0, -1.0, 1.0)  # canonical real part
        np.testing.assert_allclose(
            rotmat_to_quat_wxyz(quat_wxyz_to_mat(quat)), quat, atol=1e-12
        )

    def test_rot6d_round_trip(self):
        rng = np.random.default_rng(1)
        quat = rng.normal(size=(8, 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        mats = quat_wxyz_to_mat(quat)
        np.testing.assert_allclose(rot6d_to_mat(rotmat_to_6d(mats)), mats, atol=1e-12)

    def test_yaw_aligned_frame_keeps_yaw_only(self):
        # 30 deg roll + 45 deg yaw; the yaw-aligned frame must retain only the yaw.
        yaw, roll = np.deg2rad(45.0), np.deg2rad(30.0)
        R_yaw = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
        )
        R_roll = np.array(
            [[1.0, 0.0, 0.0], [0.0, np.cos(roll), -np.sin(roll)], [0.0, np.sin(roll), np.cos(roll)]]
        )
        R_yaw = yaw_aligned_frame(R_yaw @ R_roll)
        np.testing.assert_allclose(R_yaw, R_yaw, atol=1e-12)
        np.testing.assert_allclose(R_yaw[:, 2], [0.0, 0.0, 1.0], atol=1e-12)

    def test_root_encode_decode_recovers_global_pose(self):
        rng = np.random.default_rng(2)
        quats = rng.normal(size=(5, 4))
        quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
        positions = rng.normal(size=(5, 3))

        rot6d = encode_local_rotation(quats)
        R_yaw = yaw_aligned_frame(quat_wxyz_to_mat(quats[0:1])[0])
        dp = (R_yaw.T @ (positions - positions[0]).T).T

        p_hat, R_hat = decode_local_root(dp, rot6d, positions[0], R_yaw)
        np.testing.assert_allclose(p_hat, positions, atol=1e-12)
        np.testing.assert_allclose(R_hat, quat_wxyz_to_mat(quats), atol=1e-12)


class HumanoidPolicyBridgeTests(unittest.TestCase):
    def test_norm_params_mask_rot6d_only(self):
        policy = _identity_policy()
        self.assertEqual(int(policy.state_mask.sum()), 31)  # 29 dof + 2 gripper
        self.assertFalse(policy.state_mask[0:6].any())  # rot6d never q99-normalized
        self.assertEqual(int(policy.action_mask.sum()), 34)  # 3 dp + 29 dof + 2 gripper
        self.assertFalse(policy.action_mask[3:9].any())

    def test_degenerate_stats_fall_back_to_identity(self):
        flat = {"q01": [0.5] * 38, "q99": [0.5] * 38}
        policy = HumanoidPolicy.__new__(HumanoidPolicy)
        policy.norm_key = NORM_KEY
        policy._build_norm_params(flat, flat)
        self.assertFalse(policy.state_mask.any())
        self.assertFalse(policy.action_mask.any())

    def test_wrong_stats_width_is_rejected(self):
        policy = HumanoidPolicy.__new__(HumanoidPolicy)
        policy.norm_key = NORM_KEY
        with self.assertRaises(ValueError):
            policy._build_norm_params({"q01": [0.0] * 37, "q99": [1.0] * 37}, IDENTITY_STATS)

    def test_split_sim_state_honours_quat_order(self):
        state = _sim_state()
        state[3:7] = [0.0, 0.0, 0.0, 1.0]  # xyzw unit quaternion about z
        pos, quat_wxyz, dof, grip = _identity_policy(quat_order="xyzw")._split_sim_state(state)
        np.testing.assert_allclose(quat_wxyz, [1.0, 0.0, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(pos, [0.12, -0.05, 1.01], atol=1e-7)
        self.assertEqual(dof.shape, (29,))
        self.assertEqual(grip.shape, (2,))

        with self.assertRaises(ValueError):
            _identity_policy()._split_sim_state(np.zeros(37, dtype=np.float32))

    def test_sim_to_model_state_layout(self):
        policy = _identity_policy()
        state = _sim_state()
        pos, quat, dof, grip = policy._split_sim_state(state)
        raw = policy._sim_to_model_raw_state(pos, quat, dof, grip)
        self.assertEqual(raw.shape, (MODEL_STATE_DIM,))
        # Identity rotation -> rot6d is the first two columns of I.
        np.testing.assert_allclose(raw[0:6], [1, 0, 0, 0, 1, 0], atol=1e-7)
        np.testing.assert_allclose(raw[6:35], state[7:36], atol=1e-7)
        np.testing.assert_allclose(raw[35:37], state[36:38], atol=1e-7)

        model_state = policy._prepare_model_state(raw)
        self.assertEqual(model_state.shape, (1, MODEL_STATE_DIM))
        np.testing.assert_allclose(model_state[0], raw, atol=1e-7)

    def test_shoulder_pitch_sim_coords_flip_input(self):
        state = _sim_state()
        args = _identity_policy()._split_sim_state(state)
        model_raw = _identity_policy(right_shoulder="model")._sim_to_model_raw_state(*args)
        sim_raw = _identity_policy(right_shoulder="sim")._sim_to_model_raw_state(*args)
        flipped = RIGHT_SHOULDER_PITCH_DOF_INDEX + 6
        self.assertAlmostEqual(sim_raw[flipped], -model_raw[flipped], places=6)
        others = [i for i in range(MODEL_STATE_DIM) if i != flipped]
        np.testing.assert_allclose(sim_raw[others], model_raw[others], atol=1e-7)

    def test_normalization_clips_and_inverts(self):
        stats = {"q01": [-2.0] * 38, "q99": [2.0] * 38}
        policy = HumanoidPolicy.__new__(HumanoidPolicy)
        policy.norm_key = NORM_KEY
        policy._build_norm_params(stats, stats)
        raw = np.zeros(MODEL_ACTION_DIM, dtype=np.float64)
        raw[0:3] = [1.0, -2.0, 4.0]  # last value is out of range -> clipped
        params = (policy.action_q01, policy.action_q99, policy.action_mask)
        normalized = policy._normalize_masked(raw, *params)
        np.testing.assert_allclose(normalized[0:3], [0.5, -1.0, 1.0], atol=1e-7)
        back = policy._denormalize_masked(normalized, *params)
        np.testing.assert_allclose(back[0:3], [1.0, -2.0, 2.0], atol=1e-6)
        # Unmasked rot6d channels pass through untouched in both directions.
        np.testing.assert_allclose(normalized[3:9], raw[3:9], atol=1e-7)

    def test_predict_action_round_trips_through_the_bridge(self):
        normalized = np.zeros((1, ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)
        normalized[:, :, 3:9] = [1, 0, 0, 0, 1, 0]  # identity rotation chunk
        normalized[:, :, 9:38] = np.linspace(-0.5, 0.5, 29)
        normalized[:, :, 38:40] = [0.25, 0.75]
        model = _FakeModel(normalized)
        policy = _identity_policy(model=model)

        state = _sim_state()
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        resp = policy.predict_action({"observation/image": image, "observation/state": state, "prompt": "go"})

        self.assertTrue(resp["ready"])
        self.assertEqual(resp["actions"].shape, (ACTION_HORIZON, SIM_STATE_DIM))
        self.assertEqual(resp["model_actions"].shape, (ACTION_HORIZON, MODEL_ACTION_DIM))
        self.assertEqual(resp["norm_key"], NORM_KEY)
        # dp == 0 and identity rotation -> every step repeats the reference pose.
        np.testing.assert_allclose(resp["actions"][:, 0:3], np.tile(state[0:3], (ACTION_HORIZON, 1)), atol=1e-6)
        np.testing.assert_allclose(resp["actions"][:, 3:7], np.tile([1, 0, 0, 0], (ACTION_HORIZON, 1)), atol=1e-6)
        np.testing.assert_allclose(resp["actions"][0, 7:36], np.linspace(-0.5, 0.5, 29), atol=1e-6)
        np.testing.assert_allclose(resp["actions"][0, 36:38], [0.25, 0.75], atol=1e-6)

        # The model sees one example with the packed 37-dim state and a PIL-able image.
        example = model.seen[0][0]
        self.assertEqual(example["lang"], "go")
        self.assertEqual(example["state"].shape, (1, MODEL_STATE_DIM))
        self.assertEqual(len(example["image"]), 1)

    def test_predict_action_accepts_flat_and_examples_forms(self):
        normalized = np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)
        normalized[:, 3:9] = [1, 0, 0, 0, 1, 0]
        policy = _identity_policy(model=_FakeModel(normalized))
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        state = _sim_state()

        flat = policy.predict_action({"image": image, "state": state, "lang": None})
        self.assertTrue(flat["ready"])
        self.assertEqual(policy.model.seen[-1][0]["lang"], "")

        nested = policy.predict_action(
            {"examples": [{"image": [image], "lang": "nested", "state": state}]}
        )
        self.assertTrue(nested["ready"])
        np.testing.assert_allclose(nested["actions"], flat["actions"], atol=1e-7)

    def test_missing_inputs_raise(self):
        policy = _identity_policy(model=_FakeModel(np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM))))
        with self.assertRaises(ValueError):
            policy.predict_action({"state": _sim_state()})
        with self.assertRaises(ValueError):
            policy.predict_action({"image": np.zeros((4, 4, 3), dtype=np.uint8)})
        with self.assertRaises(ValueError):
            policy.predict_action(
                {"image": np.zeros((4, 4), dtype=np.uint8), "state": _sim_state()}
            )
        with self.assertRaises(ValueError):
            policy.predict_action(
                {
                    "image": np.full((4, 4, 3), 2.0, dtype=np.float32),
                    "state": _sim_state(),
                }
            )

    def test_not_ready_state_returns_empty_chunk_without_inference(self):
        model = _FakeModel(np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32))
        policy = _identity_policy(model=model)
        state = _sim_state()
        state[5] = np.nan
        resp = policy.predict_action(
            {"image": np.zeros((4, 4, 3), dtype=np.uint8), "state": state}
        )
        self.assertFalse(resp["ready"])
        self.assertEqual(resp["reason"], "non_finite_quat")
        self.assertEqual(resp["actions"].shape, (0, SIM_STATE_DIM))
        self.assertEqual(resp["normalized_actions"].shape, (0, MODEL_ACTION_DIM))
        self.assertEqual(model.seen, [])

        degenerate = _sim_state()
        degenerate[3:7] = 0.0
        self.assertEqual(
            policy.predict_action(
                {"image": np.zeros((4, 4, 3), dtype=np.uint8), "state": degenerate}
            )["reason"],
            "degenerate_quaternion",
        )

    def test_unexpected_action_width_is_rejected(self):
        policy = _identity_policy(model=_FakeModel(np.zeros((ACTION_HORIZON, 39), dtype=np.float32)))
        with self.assertRaises(ValueError):
            policy.predict_action(
                {"image": np.zeros((4, 4, 3), dtype=np.uint8), "state": _sim_state()}
            )


class DumpAndLiveLogTests(unittest.TestCase):
    def _policy_with_dump(self, tmp: str, dump_every: int = 1):
        normalized = np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)
        normalized[:, 3:9] = [1, 0, 0, 0, 1, 0]
        policy = _identity_policy(model=_FakeModel(normalized))
        policy._dumper = InferenceDumper(
            tmp, dump_every=dump_every, session_id="session", session_meta={"norm_key": NORM_KEY}
        )
        return policy

    def _infer(self, policy):
        return policy.predict_action(
            {
                "observation/image": np.zeros((8, 8, 3), dtype=np.uint8),
                "observation/state": _sim_state(),
                "prompt": "dump me",
            }
        )

    def test_dump_records_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._policy_with_dump(tmp)
            self._infer(policy)

            session = Path(tmp) / "session"
            self.assertEqual(
                json.loads((session / "session_meta.json").read_text())["norm_key"], NORM_KEY
            )
            step = session / "000000"
            self.assertEqual((step / "lang.txt").read_text(), "dump me")
            for name in ("state_client", "state_raw", "state_model", "image_00"):
                self.assertTrue((step / f"{name}.npy").exists(), name)
            np.testing.assert_allclose(
                np.load(step / "state_client.npy"), _sim_state(), atol=1e-7
            )
            self.assertEqual(np.load(step / "actions.npy").shape, (ACTION_HORIZON, SIM_STATE_DIM))
            self.assertEqual(
                np.load(step / "normalized_actions_online.npy").shape,
                (ACTION_HORIZON, MODEL_ACTION_DIM),
            )
            # Non-array response fields stay in the scalar sidecar.
            response_meta = json.loads((step / "response_meta.json").read_text())
            self.assertEqual(response_meta["norm_key"], NORM_KEY)
            self.assertTrue(response_meta["ready"])
            self.assertEqual(json.loads((step / "meta.json").read_text())["num_images"], 1)

    def test_dump_every_skips_steps_and_never_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._policy_with_dump(tmp, dump_every=2)
            self._infer(policy)
            self._infer(policy)
            session = Path(tmp) / "session"
            self.assertTrue((session / "000000").is_dir())
            self.assertFalse((session / "000001").exists())

            # A broken dump target is logged, not propagated to the caller.
            policy._dumper.session_dir = Path(tmp) / "file-not-a-dir"
            policy._dumper.session_dir.write_text("")
            self.assertTrue(self._infer(policy)["ready"])

    def test_dump_every_must_be_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                InferenceDumper(tmp, dump_every=0)

    def test_live_log_writes_one_record_per_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.jsonl"
            logger = _LiveLogger(path, to_console=False)
            actions = np.zeros((ACTION_HORIZON, SIM_STATE_DIM), dtype=np.float32)
            actions[:, 0:3] = 0.5
            logger.log_step(
                request_id="live-1",
                lang="go",
                sim_state=_sim_state(),
                normalized_actions=np.full((ACTION_HORIZON, MODEL_ACTION_DIM), 0.25),
                sim_actions=actions,
                latency_ms=12.345,
            )
            record = json.loads(path.read_text().strip())
            self.assertEqual((record["step"], record["request_id"]), (0, "live-1"))
            self.assertEqual(record["action_shape"], [ACTION_HORIZON, SIM_STATE_DIM])
            self.assertEqual(record["action_pos_first"], [0.5, 0.5, 0.5])
            self.assertEqual(record["norm_abs_mean"], 0.25)
            self.assertEqual(record["latency_ms"], 12.35)


class ServiceProtocolTests(unittest.TestCase):
    def _service(self, policy=None):
        service = PolicyService.__new__(PolicyService)
        service.policy = policy or _identity_policy(
            model=_FakeModel(np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32))
        )
        service.metadata = build_metadata(service.policy)
        return service

    def test_metadata_contract(self):
        metadata = self._service().get_metadata()
        self.assertEqual(metadata["env"], ENV_NAME)
        self.assertEqual(metadata["sim_action_dim"], SIM_STATE_DIM)
        self.assertEqual(metadata["model_action_dim"], MODEL_ACTION_DIM)
        self.assertEqual(metadata["model_state_dim"], MODEL_STATE_DIM)
        self.assertEqual(metadata["action_dim"], MODEL_ACTION_DIM)
        self.assertEqual(metadata["action_horizon"], ACTION_HORIZON)
        self.assertEqual(metadata["quat_order"], "wxyz")
        self.assertFalse(metadata["used_lora"])

    def test_ping_and_reset(self):
        service = self._service()
        ping = service.handle({"__rpc__": "ping", "request_id": "r1"})
        self.assertEqual((ping["ok"], ping["type"], ping["request_id"]), (True, "ping", "r1"))
        reset = service.handle({"__rpc__": "reset", "request_id": "r2"})
        self.assertEqual((reset["ok"], reset["type"]), (True, "reset"))
        self.assertTrue(service.handle({"type": "reset", "payload": {}})["ok"])

    def test_infer_envelope_for_rpc_and_flat_forms(self):
        normalized = np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)
        normalized[:, 3:9] = [1, 0, 0, 0, 1, 0]
        service = self._service(_identity_policy(model=_FakeModel(normalized)))
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        state = _sim_state()

        rpc = service.handle(
            {
                "__rpc__": "infer",
                "request_id": "rpc-1",
                "payload": {"observation/image": image, "observation/state": state, "prompt": "p"},
            }
        )
        self.assertEqual((rpc["ok"], rpc["status"], rpc["type"]), (True, "ok", "inference_result"))
        self.assertEqual(rpc["request_id"], "rpc-1")
        self.assertTrue(rpc["data"]["ready"])
        self.assertIn("infer_ms", rpc["server_timing"])

        flat = service.handle({"type": "infer", "image": image, "state": state, "lang": "p"})
        self.assertTrue(flat["ok"])
        np.testing.assert_allclose(flat["data"]["actions"], rpc["data"]["actions"], atol=1e-7)

        legacy_alias = service.handle(
            {"__rpc__": "predict_action", "payload": {"image": image, "state": state}}
        )
        self.assertTrue(legacy_alias["ok"])

    def test_errors_are_encoded_not_raised(self):
        service = self._service()
        unknown = service.handle({"__rpc__": "does_not_exist", "request_id": "x"})
        self.assertEqual((unknown["ok"], unknown["status"], unknown["type"]), (False, "error", "unknown"))
        self.assertIn("does_not_exist", unknown["error"]["message"])

        not_a_dict = service.handle(["nope"])
        self.assertFalse(not_a_dict["ok"])

        failed_infer = service.handle({"__rpc__": "infer", "payload": {"state": _sim_state()}})
        self.assertEqual((failed_infer["ok"], failed_infer["type"]), (False, "inference_result"))
        self.assertIn("image is required", failed_infer["error"]["message"])


class MsgpackCodecTests(unittest.TestCase):
    def test_response_envelope_round_trip(self):
        response = {
            "status": "ok",
            "ok": True,
            "data": {
                "actions": np.arange(12, dtype=np.float32).reshape(3, 4),
                "action_horizon": ACTION_HORIZON,
                "norm_key": NORM_KEY,
            },
        }
        decoded = msgpack_numpy.unpackb(msgpack_numpy.packb(response))
        np.testing.assert_array_equal(decoded["data"]["actions"], response["data"]["actions"])
        self.assertEqual(decoded["data"]["actions"].dtype, np.float32)
        self.assertEqual(decoded["data"]["norm_key"], NORM_KEY)

    def test_object_arrays_are_rejected(self):
        with self.assertRaises(ValueError):
            msgpack_numpy.packb({"bad": np.array([{"a": 1}], dtype=object)})


class LoraMergeTests(unittest.TestCase):
    def test_detection_and_merge(self):
        prefix = "action_model.model.base_model.model.transformer_blocks.0.attn1.to_q"
        base_w = torch.zeros(4, 3)
        lora_a = torch.ones(2, 3)
        lora_b = torch.ones(4, 2)
        state_dict = {
            f"{prefix}.base_layer.weight": base_w,
            f"{prefix}.base_layer.bias": torch.arange(4, dtype=torch.float32),
            f"{prefix}.lora_A.default.weight": lora_a,
            f"{prefix}.lora_B.default.weight": lora_b,
            "action_model.model.base_model.model.proj_out_2.weight": torch.ones(2, 2),
            "qwen_vl_interface.model.embed.weight": torch.zeros(1, 2),
        }
        self.assertTrue(state_dict_has_lora(state_dict))
        self.assertFalse(state_dict_has_lora({"action_model.model.proj_out_2.weight": base_w}))

        merged = merge_peft_lora_state_dict(state_dict, rank=2, lora_alpha=4)
        target = "action_model.model.transformer_blocks.0.attn1.to_q"
        self.assertEqual(
            set(merged),
            {
                f"{target}.weight",
                f"{target}.bias",
                "action_model.model.proj_out_2.weight",
                "qwen_vl_interface.model.embed.weight",
            },
        )
        # delta = B @ A * (alpha / r) = 2 * ones(4, 3) * 2
        torch.testing.assert_close(merged[f"{target}.weight"], torch.full((4, 3), 4.0))
        torch.testing.assert_close(merged[f"{target}.bias"], torch.arange(4, dtype=torch.float32))

    def test_incomplete_lora_triple_raises(self):
        prefix = "action_model.model.base_model.model.attn1.to_q"
        with self.assertRaises(KeyError):
            merge_peft_lora_state_dict(
                {f"{prefix}.lora_A.default.weight": torch.ones(2, 3)}, rank=2, lora_alpha=4
            )

    def test_unnorm_key_resolution(self):
        self.assertEqual(check_unnorm_key({NORM_KEY: {}}, None), NORM_KEY)
        self.assertEqual(check_unnorm_key({NORM_KEY: {}, "other": {}}, "other"), "other")
        with self.assertRaises(AssertionError):
            check_unnorm_key({NORM_KEY: {}, "other": {}}, None)
        with self.assertRaises(AssertionError):
            check_unnorm_key({NORM_KEY: {}}, "missing")


class _TinyPolicy(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.action_model = torch.nn.Linear(2, 2, bias=False)


class ModelLoadingTests(unittest.TestCase):
    def _run_dir(self, tmp: str, **config_extra) -> Path:
        run_dir = Path(tmp) / "run"
        (run_dir / "checkpoints").mkdir(parents=True)
        config = {
            "framework": {"qwenvl": {"base_vlm": "/weights/from-run"}},
            "datasets": {"vla_data": {"image_size": [224, 224]}},
            "trainer": {"pretrained_checkpoint": "/some/pretrain/checkpoints/steps_1.pt"},
        }
        config.update(config_extra)
        OmegaConf.save(OmegaConf.create(config), run_dir / "config.yaml")
        (run_dir / "dataset_statistics.json").write_text(
            json.dumps({NORM_KEY: {"state": IDENTITY_STATS, "action": IDENTITY_STATS}})
        )
        torch.save({"action_model.weight": torch.eye(2)}, run_dir / "checkpoints" / "m.pt")
        return run_dir

    def test_run_config_resolution_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp)
            ckpt = run_dir / "checkpoints" / "m.pt"

            cfg = model_loading.load_run_config(ckpt)
            self.assertEqual(cfg.framework.qwenvl.base_vlm, "/weights/from-run")
            # A training-only pointer at the pretrain checkpoint is dropped.
            self.assertIsNone(cfg.trainer.pretrained_checkpoint)

            OmegaConf.save(
                OmegaConf.create({"framework": {"qwenvl": {"base_vlm": "/weights/from-infer"}}}),
                run_dir / "inference_config.yaml",
            )
            self.assertEqual(
                model_loading.load_run_config(ckpt).framework.qwenvl.base_vlm,
                "/weights/from-infer",
            )

            cfg = model_loading.load_run_config(
                ckpt,
                base_vlm="/weights/from-cli",
                overrides=["framework.qwenvl.max_pixels=200704"],
            )
            self.assertEqual(cfg.framework.qwenvl.base_vlm, "/weights/from-cli")
            self.assertEqual(cfg.framework.qwenvl.max_pixels, 200704)

    def test_missing_artifacts_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp)
            ckpt = run_dir / "checkpoints" / "m.pt"
            with self.assertRaises(FileNotFoundError):
                model_loading.load_run_config(run_dir / "checkpoints" / "absent.pt")
            with self.assertRaises(ValueError):
                model_loading.load_run_config(run_dir / "config.yaml")
            with self.assertRaises(FileNotFoundError):
                model_loading.load_run_config(ckpt, inference_config=str(run_dir / "absent.yaml"))

            (run_dir / "dataset_statistics.json").unlink()
            self.assertIsNone(model_loading.load_norm_stats(ckpt, required=False))
            with self.assertRaises(FileNotFoundError):
                model_loading.load_norm_stats(ckpt)

    def test_load_model_builds_policy_and_attaches_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp)
            ckpt = run_dir / "checkpoints" / "m.pt"
            original = model_loading.build_policy
            model_loading.build_policy = _TinyPolicy
            try:
                model = model_loading.load_model(str(ckpt), base_vlm="/weights/cli")
                torch.testing.assert_close(model.action_model.weight, torch.eye(2))
                self.assertEqual(model.config.framework.qwenvl.base_vlm, "/weights/cli")
                self.assertIn(NORM_KEY, model.norm_stats)

                # The strict contract from the trainer is reused as-is.
                torch.save({"unexpected.weight": torch.eye(2)}, ckpt)
                with self.assertRaises(RuntimeError):
                    model_loading.load_model(str(ckpt))
            finally:
                model_loading.build_policy = original

    def test_lora_checkpoint_requires_a_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp, trainer={})
            ckpt = run_dir / "checkpoints" / "m.pt"
            torch.save(
                {"action_model.model.base_model.model.q.lora_A.default.weight": torch.ones(2, 2)},
                ckpt,
            )
            with self.assertRaises(ValueError) as caught:
                model_loading.load_vla_model(ckpt, model_loader=lambda path: None)
            self.assertIn("--base_ckpt", str(caught.exception))

    def test_plain_checkpoint_reuses_the_read_state_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp)
            ckpt = run_dir / "checkpoints" / "m.pt"
            calls = {}

            def loader(path, state_dict=None):
                calls["path"] = path
                calls["state_dict"] = state_dict
                return "model"

            model, used_lora = model_loading.load_vla_model(ckpt, model_loader=loader)
            self.assertEqual((model, used_lora), ("model", False))
            self.assertEqual(calls["path"], str(ckpt))
            self.assertIn("action_model.weight", calls["state_dict"])

            # Loaders that only accept a path still work.
            model, _ = model_loading.load_vla_model(ckpt, model_loader=lambda path: path)
            self.assertEqual(model, str(ckpt))


if __name__ == "__main__":
    unittest.main()
