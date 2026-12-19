# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0

"""Probe the Awaken-Mark WebSocket endpoint without a simulator or robot."""

import argparse
import hashlib
import json
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from websockets.sync.client import ClientConnection, connect

from posttrain.server.humanoid_policy import SIM_STATE_DIM
from posttrain.server.msgpack_numpy import packb
from posttrain.server.norm_stats import DOF_JOINT_NAMES

from .protocol import (
    ACTION_SHAPE,
    CONTRACT,
    HZ,
    IMAGE_SHAPE,
    SEED_NAMESPACE,
    action_chunk,
)


def _require(message: dict, **expected: Any) -> None:
    if not isinstance(message, dict):
        raise ValueError("Expected a JSON object")
    for key, value in expected.items():
        if (
            key not in message
            or message[key] != value
            or isinstance(message[key], bool) != isinstance(value, bool)
        ):
            raise ValueError(f"Expected {key}={value!r}, got {message.get(key)!r}")


def validate_handshake(description: dict) -> None:
    """Check the native 30 Hz T800 contract before sending an observation."""
    _require(
        description,
        action_hz=HZ,
        native_action_hz=HZ,
        model_action_dt=1 / HZ,
        action_horizon=ACTION_SHAPE[0],
        temporal_adapter=None,
        rtc_mode="off",
    )
    _require(description.get("model"), contract_id=CONTRACT, service_api_version="v2")
    semantics = description.get("semantics")
    root = ["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz"]
    _require(
        semantics,
        coordinate_frame="world",
        quaternion_convention="wxyz",
        right_shoulder_pitch_coords="model",
        hand_semantics="binary:closed01->closed01",
        joint_order=[*root, *DOF_JOINT_NAMES, "left_hand", "right_hand"],
    )
    _require(semantics.get("image"), shape=list(IMAGE_SHAPE), dtype="uint8", layout="HWC")
    _require(semantics.get("state"), shape=[SIM_STATE_DIM], dtype="float32", state_input_mode="absolute")
    _require(
        semantics.get("action"),
        shape=list(ACTION_SHAPE),
        dtype="float32",
        root_output_mode="absolute",
        joint_output_mode="absolute",
    )


def _exchange(ws: ClientConnection, request: dict, response_type: str) -> dict:
    request_id = uuid4().hex
    ws.send(packb(dict(request, request_id=request_id)))
    response = json.loads(ws.recv(timeout=120))
    _require(response, request_id=request_id)
    if response.get("ok") is not True:
        raise RuntimeError(response.get("error", "Request failed"))
    _require(response, type=response_type)
    if "episode_index" in request:
        _require(response, episode_index=request["episode_index"])
    return response


def _probe_resets(ws: ClientConnection, request: dict) -> NDArray[np.float32]:
    """Check the first native draw after each reset for a stochastic policy."""
    hashes = []
    for seed in (42, 1001, 42):
        ack = _exchange(ws, {"type": "reset", "episode_index": 0, "seed": seed}, "reset_result")
        _require(ack, seed=seed)
        response = _exchange(ws, dict(request, episode_index=0, model_action_dt=1 / HZ), "inference_result")
        actions = action_chunk(response["data"]["actions"])
        checksum = hashlib.sha256(actions.tobytes()).hexdigest()
        digest = hashlib.sha256(f"{SEED_NAMESPACE}:{seed}:0".encode()).digest()
        _require(
            response.get("eval_trace"),
            policy_seed=seed,
            draw_seed=int.from_bytes(digest[:8], "big") & ((1 << 63) - 1),
            inference_index=0,
            reset=True,
            action_sha256=checksum,
            native_action_sha256=checksum,
        )
        hashes.append(checksum)
    if hashes[0] != hashes[2] or hashes[0] == hashes[1]:
        raise ValueError("Expected matching actions for repeated seed 42 and a different draw for 1001")
    return actions


def probe(uri: str, *, seeded: bool = False) -> NDArray[np.float32]:
    """Return a [50,38] world-frame action chunk after one request or a seeded reset check."""
    state = np.zeros(SIM_STATE_DIM, dtype=np.float32)
    state[2:4] = [1.04, 1.0]  # root z and identity wxyz quaternion
    request = {
        "type": "infer",
        "image": [np.zeros(IMAGE_SHAPE, dtype=np.uint8)],
        "lang": "Walk to the box.",
        "state": state,
    }
    with connect(uri, compression=None) as ws:
        description = json.loads(ws.recv(timeout=10))
        validate_handshake(description)
        if seeded:
            _require(description, uses_policy_seed=True, reset_semantics="state_and_rng")
            return _probe_resets(ws, request)
        response = _exchange(ws, request, "inference_result")
    return action_chunk(response["data"]["actions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="ws://127.0.0.1:19300")
    parser.add_argument(
        "--seeded", action="store_true", help="Check 42/1001/42 resets and native action hashes"
    )
    args = parser.parse_args()
    chunk = probe(args.uri, seeded=args.seeded)
    print(f"OK: {chunk.shape} {chunk.dtype}, 30 Hz, unit quaternions and binary hands")
