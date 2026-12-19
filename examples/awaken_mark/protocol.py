# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0

"""Awaken-Mark v2 wire layout shared by the T800 server and its standalone probe."""

import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from posttrain.model.checkpoint_bundle import sha256_file
from posttrain.server.humanoid_policy import (
    ACTION_HORIZON,
    SIM_GRIP_SLICE,
    SIM_QUAT_SLICE,
    SIM_STATE_DIM,
)
from posttrain.server.msgpack_numpy import unpack_array
from posttrain.server.norm_stats import DOF_JOINT_NAMES

IMAGE_SHAPE = (224, 224, 3)
ACTION_SHAPE = (ACTION_HORIZON, SIM_STATE_DIM)
HZ = 30
CONTRACT = "t800-simulation-v1"
# This protocol constant is part of every seeded prediction's SHA-256 input.
SEED_NAMESPACE = "simlab-v3"


def metadata(checkpoint: Path, *, joint_no_clip: bool) -> dict[str, Any]:
    """Describe a synchronous native 30 Hz policy and identify its weights and statistics."""
    run = checkpoint.parent.parent
    return {
        "name": "awaken",
        "model": {"contract_id": CONTRACT, "service_api_version": "v2"},
        "semantics": {
            "api_version": "v2",
            "contract_id": CONTRACT,
            "qpos_semantics_version": "t800_hand-v1",
            "right_shoulder_pitch_coords": "model",
            "coordinate_frame": "world",
            "quaternion_convention": "wxyz",
            "hand_semantics": "binary:closed01->closed01",
            "control_timing": "one action per simulator step",
            "joint_order": [
                "root_x",
                "root_y",
                "root_z",
                "root_qw",
                "root_qx",
                "root_qy",
                "root_qz",
                *DOF_JOINT_NAMES,
                "left_hand",
                "right_hand",
            ],
            "state": {
                "mode": "qpos",
                "dtype": "float32",
                "shape": [SIM_STATE_DIM],
                "state_input_mode": "absolute",
            },
            "action": {
                "field": "actions",
                "dtype": "float32",
                "shape": list(ACTION_SHAPE),
                "root_output_mode": "absolute",
                "joint_output_mode": "absolute",
            },
            "image": {
                "dtype": "uint8",
                "shape": list(IMAGE_SHAPE),
                "layout": "HWC",
                "camera_key": "head_left_camera",
                "preset": "odin2-eval-left",
                "pipeline": "native-target-pinhole",
            },
        },
        "model_identity": {
            "checkpoint_id": "sha256:" + sha256_file(checkpoint),
            "statistics_id": "sha256:" + sha256_file(run / "dataset_statistics.json"),
            "config_id": "sha256:" + sha256_file(run / "config.yaml"),
        },
        "action_hz": HZ,
        "native_action_hz": HZ,
        "model_action_dt": 1 / HZ,
        "action_horizon": ACTION_HORIZON,
        "temporal_adapter": None,
        "rtc_mode": "off",
        "joint_no_clip": joint_no_clip,
        "eval_instance": uuid4().hex,
        "reset_semantics": "state_and_rng",
        "uses_policy_seed": True,
        "eval_seed_scheme": f"{SEED_NAMESPACE}:policy_seed:inference_index/sha256-be63",
    }


def decode_array(obj: dict) -> dict | np.ndarray:
    """Only accept the two numeric array layouts used by the Awaken-Mark client."""
    if b"__ndarray__" not in obj:
        return obj
    dtype, shape, data = obj.get(b"dtype"), obj.get(b"shape"), obj.get(b"data")
    if not ((dtype == "|u1" and shape == list(IMAGE_SHAPE)) or (dtype == "<f4" and shape == [SIM_STATE_DIM])):
        raise ValueError("Expected an RGB uint8[224,224,3] image or float32[38] state")
    if (
        not isinstance(data, bytes)
        or any(type(n) is not int for n in shape)
        or len(data) != math.prod(shape) * np.dtype(dtype).itemsize
    ):
        raise ValueError("Invalid array byte length")
    return unpack_array(obj)


def action_chunk(values: Any, *, binarize_hands: bool = False) -> NDArray[np.float32]:
    """Validate world xyz, unit wxyz, 29 joints in radians and closed01 hands for all 50 rows.

    The server thresholds raw policy hands. A client must reject nonbinary wire values.
    """
    actions = np.array(values, dtype="<f4", order="C", copy=True)
    if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
        raise ValueError(f"Expected a finite {ACTION_SHAPE} absolute action chunk")
    if not np.allclose(np.linalg.norm(actions[:, SIM_QUAT_SLICE], axis=-1), 1, atol=1e-3, rtol=0):
        raise ValueError("Invalid output quaternion")
    hands = actions[:, SIM_GRIP_SLICE]
    if binarize_hands:
        hands[:] = hands >= 0.5
    elif not np.isin(hands, [0, 1]).all():
        raise ValueError("Expected binary closed01 hand commands")
    return actions
