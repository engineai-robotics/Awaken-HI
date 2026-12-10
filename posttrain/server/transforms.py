"""Pure-numpy root-frame coordinate transforms used by the inference policy.

Semantics:
  R_yaw = yaw-aligned frame (z up, yaw only) of a reference rotation.
  rot6d = flatten_col_major((R_yaw^T @ R)[:, :2]).
  dp    = R_yaw^T @ (p - p_ref).

The implementations live in :mod:`posttrain.data.transform.root_frame` so
training and inference share one copy of the math.
"""

from posttrain.data.transform.root_frame import (
    decode_local_root,
    encode_local_rotation,
    quat_wxyz_to_mat,
    rot6d_to_mat,
    rotmat_to_6d,
    rotmat_to_quat_wxyz,
    yaw_aligned_frame,
)

__all__ = [
    "decode_local_root",
    "encode_local_rotation",
    "quat_wxyz_to_mat",
    "rot6d_to_mat",
    "rotmat_to_6d",
    "rotmat_to_quat_wxyz",
    "yaw_aligned_frame",
]
