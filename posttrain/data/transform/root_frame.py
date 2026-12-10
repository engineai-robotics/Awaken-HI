# SPDX-FileCopyrightText: Copyright (c) 2025-2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0
# Humanoid root pose encoded in the yaw-aligned frame of the current state.
#
# This transform re-encodes the raw root pose (``gmr_root_pos`` +
# ``gmr_root_rot``) into a representation expressed in the yaw-aligned
# local frame of the CURRENT observation state. This matches deployable
# relative-trajectory policies such as UMI: future actions are relative to the
# current observable pose, not to a future action frame.
#
# Packed action / state layout (see HumanoidRobotConfig):
# Action has 40 dims:
#   [0:3]   dp      : root position delta in the current state's yaw-aligned frame
#   [3:9]   rot6d   : first two columns of (R_yaw^T @ R_t), flattened column-major
#   [9:38]  dof_pos : 29 whole-body joint angles (absolute)
#   [38:39] left gripper
#   [39:40] right gripper
# State has 37 dims and omits the constant dp channel:
#   [0:6]   rot6d
#   [6:35]  dof_pos
#   [35:37] gripper
#
# The re-encoding is carried in-place on the raw source subkeys so that the
# downstream packing/normalization pipeline needs no special casing:
#   - ``*.gmr_root_pos`` (3D) is overwritten with ``dp`` (3D, same width)
#   - ``*.gmr_root_rot`` (4D wxyz) is overwritten with ``rot6d`` (6D)
# ``dof_pos`` and ``gripper`` are left untouched (absolute). State reads
# ``gmr_root_pos`` only as an auxiliary reference and pops it before packing.
#
# Reference frame from the current observation state (p_ref, R_ref):
#   z = world up [0,0,1]
#   x = normalize(project_to_xy(R_ref[:, 0]))  (body +X forward; fallback body +Y)
#   y = z x x ; x = y x z  (re-orthogonalize)
#   R_yaw = [x | y | z]  (columns in world coords, yaw only)
# Encode (per frame t in the chunk):
#   dp_t    = R_yaw^T (p_t - p_ref)
#   rot6d_t = flatten_col_major((R_yaw^T R_t)[:, :2])
# The state (single observation frame) uses itself as the reference and
# only emits ``rot6d = R_yaw^T R_current``.

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from .base import ModalityTransform

_EPS = 1e-6


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) to rotation matrix. q: (...,4) -> (...,3,3)."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.maximum(norm, _EPS)
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix(es) to wxyz quaternion(s). (...,3,3) -> (...,4).

    Inverse of ``quat_wxyz_to_mat``. Uses the numerically stable branch based on
    the largest diagonal term and canonicalizes to a non-negative real part so
    the sign is deterministic (q and -q represent the same rotation).
    """
    R = np.asarray(R, dtype=np.float64)
    m00 = R[..., 0, 0]
    m11 = R[..., 1, 1]
    m22 = R[..., 2, 2]
    m21 = R[..., 2, 1]
    m12 = R[..., 1, 2]
    m02 = R[..., 0, 2]
    m20 = R[..., 2, 0]
    m10 = R[..., 1, 0]
    m01 = R[..., 0, 1]

    trace = m00 + m11 + m22
    batch_shape = R.shape[:-2]
    w = np.empty(batch_shape, dtype=np.float64)
    x = np.empty(batch_shape, dtype=np.float64)
    y = np.empty(batch_shape, dtype=np.float64)
    z = np.empty(batch_shape, dtype=np.float64)

    cond_tr = trace > 0.0
    cond0 = (~cond_tr) & (m00 >= m11) & (m00 >= m22)
    cond1 = (~cond_tr) & (~cond0) & (m11 >= m22)
    cond2 = (~cond_tr) & (~cond0) & (~cond1)

    # trace > 0 branch
    s = np.sqrt(np.maximum(trace + 1.0, _EPS)) * 2.0  # s = 4w
    w = np.where(cond_tr, 0.25 * s, w)
    x = np.where(cond_tr, (m21 - m12) / s, x)
    y = np.where(cond_tr, (m02 - m20) / s, y)
    z = np.where(cond_tr, (m10 - m01) / s, z)

    # m00 largest
    s0 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, _EPS)) * 2.0  # s = 4x
    w = np.where(cond0, (m21 - m12) / s0, w)
    x = np.where(cond0, 0.25 * s0, x)
    y = np.where(cond0, (m01 + m10) / s0, y)
    z = np.where(cond0, (m02 + m20) / s0, z)

    # m11 largest
    s1 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, _EPS)) * 2.0  # s = 4y
    w = np.where(cond1, (m02 - m20) / s1, w)
    x = np.where(cond1, (m01 + m10) / s1, x)
    y = np.where(cond1, 0.25 * s1, y)
    z = np.where(cond1, (m12 + m21) / s1, z)

    # m22 largest
    s2 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, _EPS)) * 2.0  # s = 4z
    w = np.where(cond2, (m10 - m01) / s2, w)
    x = np.where(cond2, (m02 + m20) / s2, x)
    y = np.where(cond2, (m12 + m21) / s2, y)
    z = np.where(cond2, 0.25 * s2, z)

    quat = np.stack([w, x, y, z], axis=-1)
    quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), _EPS)
    # Canonicalize sign to a non-negative real part for determinism.
    neg = quat[..., 0:1] < 0.0
    quat = np.where(neg, -quat, quat)
    return quat


def yaw_aligned_frame(R0: np.ndarray) -> np.ndarray:
    """Yaw-aligned frame (z up) from the yaw of R0. Columns [x, y, z]."""
    z = np.array([0.0, 0.0, 1.0])
    fwd = R0[:, 0].copy()
    fwd_xy = np.array([fwd[0], fwd[1], 0.0])
    if np.linalg.norm(fwd_xy) < _EPS:
        fwd = R0[:, 1].copy()
        fwd_xy = np.array([fwd[0], fwd[1], 0.0])
    x = fwd_xy / np.linalg.norm(fwd_xy)
    y = np.cross(z, x)
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def rotmat_to_6d(R: np.ndarray) -> np.ndarray:
    """First two columns of R, concatenated column-major. (...,3,3) -> (...,6)."""
    c0 = R[..., :, 0]
    c1 = R[..., :, 1]
    return np.concatenate([c0, c1], axis=-1)


def rot6d_to_mat(d6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt recover rotation matrix from 6D. (...,6) -> (...,3,3)."""
    a0 = d6[..., 0:3]
    a1 = d6[..., 3:6]
    b0 = a0 / np.maximum(np.linalg.norm(a0, axis=-1, keepdims=True), _EPS)
    dot = np.sum(b0 * a1, axis=-1, keepdims=True)
    b1 = a1 - dot * b0
    b1 = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), _EPS)
    b2 = np.cross(b0, b1)
    return np.stack([b0, b1, b2], axis=-1)


def encode_local_root(pos: np.ndarray, quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a (T, ...) root pose chunk relative to its first frame's yaw-aligned frame.

    Args:
        pos: (T, 3) root positions (world).
        quat_wxyz: (T, 4) root orientations, wxyz quaternion (R @ v_body = v_world).

    Returns:
        dp:    (T, 3) position delta in the chunk-start yaw-aligned frame.
        rot6d: (T, 6) first-two-columns of R_yaw^T R_t, column-major.
        p0:    (3,)   chunk-start position (world), for decoding.
        R_yaw: (3, 3) chunk-start yaw-aligned frame, for decoding.
    """
    pos = np.asarray(pos, dtype=np.float64)
    Rmat = quat_wxyz_to_mat(np.asarray(quat_wxyz, dtype=np.float64))  # (T, 3, 3)
    p0 = pos[0].copy()
    R_yaw = yaw_aligned_frame(Rmat[0])
    R_yaw_T = R_yaw.T
    dp = (R_yaw_T @ (pos - p0).T).T  # (T, 3)
    dR = np.matmul(R_yaw_T[None], Rmat)  # (T, 3, 3)
    rot6d = rotmat_to_6d(dR)  # (T, 6)
    return dp, rot6d, p0, R_yaw


def encode_local_root_from_reference(
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    ref_pos: np.ndarray,
    ref_quat_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a root pose chunk relative to a provided state reference pose."""
    pos = np.asarray(pos, dtype=np.float64)
    Rmat = quat_wxyz_to_mat(np.asarray(quat_wxyz, dtype=np.float64))
    p_ref = np.asarray(ref_pos, dtype=np.float64).reshape(-1)[:3].copy()
    R_ref = quat_wxyz_to_mat(np.asarray(ref_quat_wxyz, dtype=np.float64).reshape(1, 4))[0]
    R_yaw = yaw_aligned_frame(R_ref)
    R_yaw_T = R_yaw.T
    dp = (R_yaw_T @ (pos - p_ref).T).T
    dR = np.matmul(R_yaw_T[None], Rmat)
    rot6d = rotmat_to_6d(dR)
    return dp, rot6d, p_ref, R_yaw


def encode_local_rotation(quat_wxyz: np.ndarray) -> np.ndarray:
    """Encode root rotation(s) relative to the first frame's yaw-aligned frame."""
    Rmat = quat_wxyz_to_mat(np.asarray(quat_wxyz, dtype=np.float64))
    R_yaw = yaw_aligned_frame(Rmat[0])
    dR = np.matmul(R_yaw.T[None], Rmat)
    return rotmat_to_6d(dR)


def decode_local_root(dp: np.ndarray, rot6d: np.ndarray, p0: np.ndarray, R_yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover global (p_hat (T,3), R_hat (T,3,3)) from a chunk in the yaw-aligned frame."""
    dp = np.asarray(dp, dtype=np.float64)
    rot6d = np.asarray(rot6d, dtype=np.float64)
    p_hat = p0[None] + (R_yaw @ dp.T).T
    R_hat = np.matmul(R_yaw[None], rot6d_to_mat(rot6d))
    return p_hat, R_hat


class LocalRootTransform(ModalityTransform):
    """Re-encode the root pose into the current state's yaw-aligned frame.

    The raw source subkeys are overwritten in place (read-time only):
      - ``<mod>.gmr_root_pos`` (3D) -> ``dp`` (3D)
      - ``<mod>.gmr_root_rot`` (4D wxyz) -> ``rot6d`` (6D)
    ``action`` reads position + rotation and emits ``dp`` + ``rot6d`` using the
    current state pose as reference. ``state.gmr_root_pos`` is consumed as an
    auxiliary reference and popped so the constant single-frame dp channel is not
    packed.
    """

    apply_to: list[str] = Field(
        default_factory=lambda: [
            "state.gmr_root_pos",
            "state.gmr_root_rot",
            "action.gmr_root_pos",
            "action.gmr_root_rot",
        ],
        description="Root pos/rot keys (state+action) re-encoded in the yaw-aligned frame.",
    )
    pos_suffix: str = Field(default="gmr_root_pos")
    rot_suffix: str = Field(default="gmr_root_rot")

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        state_pos_key = f"state.{self.pos_suffix}"
        state_rot_key = f"state.{self.rot_suffix}"
        action_pos_key = f"action.{self.pos_suffix}"
        action_rot_key = f"action.{self.rot_suffix}"

        if state_rot_key in data:
            state_quat = np.asarray(data[state_rot_key])
            if state_quat.size > 0:
                out_dtype = (
                    state_quat.dtype
                    if np.issubdtype(state_quat.dtype, np.floating)
                    else np.float32
                )
                data[state_rot_key] = encode_local_rotation(state_quat).astype(out_dtype)

        if action_pos_key in data or action_rot_key in data:
            missing = [
                key
                for key in (state_pos_key, state_rot_key, action_pos_key, action_rot_key)
                if key not in data
            ]
            if missing:
                raise ValueError(
                    "State-referenced root action encoding requires "
                    f"state/action root pos+rot keys; missing={missing}"
                )
            state_pos = np.asarray(data[state_pos_key])
            # Use the raw state quaternion saved before state.gmr_root_rot was overwritten.
            raw_state_quat = np.asarray(state_quat)
            action_pos = np.asarray(data[action_pos_key])
            action_quat = np.asarray(data[action_rot_key])
            out_dtype = (
                action_pos.dtype
                if np.issubdtype(action_pos.dtype, np.floating)
                else np.float32
            )
            dp, rot6d, _, _ = encode_local_root_from_reference(
                action_pos,
                action_quat,
                state_pos[0],
                raw_state_quat[0],
            )
            data[action_pos_key] = dp.astype(out_dtype)
            data[action_rot_key] = rot6d.astype(out_dtype)

        # Auxiliary only: do not pack state dp.
        data.pop(state_pos_key, None)
        return data
