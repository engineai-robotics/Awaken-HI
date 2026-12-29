"""Humanoid inference policy (transport-free).

Bridges the simulator's ABSOLUTE root-pose convention to the model's
yaw-aligned relative representation. Model construction is delegated to a
``model_loader`` (see :mod:`posttrain.server.model_loading`).

Coordinate conventions
-----------------------
Simulator I/O (38 dims, ``quat_order='wxyz'`` by default)::

    sim_state[0:3]   = root_pos (global absolute xyz)
    sim_state[3:7]   = root_quat (wxyz)
    sim_state[7:36]  = dof_pos (29 whole-body joints, absolute)
    sim_state[36:38] = gripper (left, right; 0-1)

Model state (37 dims, consumed by the DiT)::

    model_state[0:6]   = rot6d  (R_yaw^T R_current, first two columns column-major)
    model_state[6:35]  = dof_pos (29)
    model_state[35:37] = gripper (2)

Model action (40 dims, predicted by the DiT)::

    action[0:3]   = dp     (root pos delta in the current-state yaw-aligned frame)
    action[3:9]   = rot6d  (R_yaw^T R_t, first two columns column-major)
    action[9:38]  = dof_pos (29, absolute)
    action[38:40] = gripper (2)

The policy returns, per chunk, a directly executable 38-dim absolute action
sequence ``[root_pos | root_quat_wxyz | dof_pos | gripper]``.
"""

from __future__ import annotations

import logging
import math
import uuid
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from posttrain.data.transform.root_frame import encode_local_root_from_reference
from posttrain.model.checkpoint_bundle import RTCError
from posttrain.server.rtc_policy import rtc_metadata, validate_policy_contract, validate_sampler
from posttrain.server.rtc_protocol import validate_prefix, validate_session_config
from posttrain.server.rtc_sampler import prepare_sampler
from posttrain.server.inference_dump import InferenceDumper
from posttrain.server.model_loading import ModelLoader, load_vla_model
from posttrain.server.norm_stats import (
    DOF_JOINT_NAMES,
    check_unnorm_key,
    read_dataset_statistics,
)
from posttrain.server.transforms import (
    decode_local_root,
    encode_local_rotation,
    yaw_aligned_frame,
    quat_wxyz_to_mat,
    rotmat_to_quat_wxyz,
)

logger = logging.getLogger(__name__)

# --- Simulator (client) absolute 38-dim layout -----------------------------
SIM_STATE_DIM = 38
SIM_POS_SLICE = slice(0, 3)
SIM_QUAT_SLICE = slice(3, 7)
SIM_DOF_SLICE = slice(7, 36)
SIM_GRIP_SLICE = slice(36, 38)

# --- Model packed layouts ---------------------------------------------------
MODEL_STATE_DIM = 37
MS_DOF_SLICE = slice(6, 35)
MS_GRIP_SLICE = slice(35, 37)

MODEL_ACTION_DIM = 40
MA_DP_SLICE = slice(0, 3)
MA_ROT6D_SLICE = slice(3, 9)
MA_DOF_SLICE = slice(9, 38)
MA_GRIP_SLICE = slice(38, 40)

DOF_DIM = 29
GRIPPER_DIM = 2
ACTION_HORIZON = 50

# --- Raw source (flat dataset_statistics.json) 38-dim layout ---------------
# [gmr_root_pos(3) | gmr_root_rot(4) | dof_pos(29) | gripper(2)]. The ACTION
# gmr_root_pos slot carries the yaw-aligned dp stats.
SRC_STATS_DIM = 38
SRC_POS_SLICE = slice(0, 3)
SRC_DOF_SLICE = slice(7, 36)
SRC_GRIP_SLICE = slice(36, 38)

# J20_SHOULDER_PITCH_R index within the 29-dim dof vector.
RIGHT_SHOULDER_PITCH_DOF_INDEX = 20

IMAGE_KEY = "observation/image"
STATE_KEY = "observation/state"
PROMPT_KEY = "prompt"

SIM_ACTION_LAYOUT = (
    "root_pos[0:3] | root_quat_wxyz[3:7] | dof_pos[7:36] (29 joints) | gripper[36:38]"
)
MODEL_ACTION_LAYOUT = (
    "dp[0:3] | rot6d[3:9] | dof_pos[9:38] (29 joints) | gripper[38:40]"
)


class HumanoidPolicy:
    """Inference wrapper bridging absolute 38-dim simulator I/O to the 37/40-dim DiT model."""

    rtc_protocol_version = None
    action_horizon = ACTION_HORIZON
    joint_no_clip = False

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        use_bf16: bool = False,
        quat_order: str = "wxyz",
        right_shoulder_pitch_coords: str = "model",
        unnorm_key: str | None = None,
        norm_stats: dict | None = None,
        stats_path: str | None = None,
        dump_dir: str | None = None,
        dump_every: int = 1,
        live_log: bool = False,
        live_log_dir: str | None = None,
        base_ckpt: str | None = None,
        lora_adapter: str | None = None,
        force_lora: bool = False,
        model_loader: ModelLoader | None = None,
        rtc_protocol_version: int | None = None,
        expected_rtc_mode: str | None = None,
    ) -> None:
        if quat_order not in ("wxyz", "xyzw"):
            raise ValueError(f"quat_order must be 'wxyz' or 'xyzw', got {quat_order!r}")
        if right_shoulder_pitch_coords not in ("model", "sim"):
            raise ValueError(
                "right_shoulder_pitch_coords must be 'model' or 'sim', "
                f"got {right_shoulder_pitch_coords!r}"
            )
        self.quat_order = quat_order
        self.right_shoulder_pitch_coords = right_shoulder_pitch_coords
        self.sim_action_layout = SIM_ACTION_LAYOUT
        self.model_action_layout = MODEL_ACTION_LAYOUT

        self.rtc_protocol_version = rtc_protocol_version
        if rtc_protocol_version not in (None, 1, 2):
            raise RTCError("RTC_MODE_MISMATCH", "Use protocol version 1 or 2")
        if rtc_protocol_version is not None and norm_stats is not None:
            raise RTCError("RTC_METADATA_CONFLICT", "Use the checkpoint normalization file for RTC")

        logger.info("Loading checkpoint from %s", ckpt_path)
        model, used_lora = load_vla_model(
            ckpt_path,
            base_ckpt=base_ckpt,
            lora_adapter=lora_adapter,
            force_lora=force_lora,
            model_loader=model_loader,
            rtc=rtc_protocol_version is not None,
            expected_rtc_mode="inference" if rtc_protocol_version == 1 else expected_rtc_mode,
            stats_path=stats_path,
        )
        self.used_lora = used_lora
        if rtc_protocol_version is not None:
            self.bundle = model.checkpoint_bundle
            head = model.action_model
            self.action_mode = self.bundle.config.get("datasets", {}).get("vla_data", {}).get("action_mode", "abs")
            self.action_mode = {"absolute": "abs", "relative": "rel"}.get(self.action_mode, self.action_mode)
            self.action_horizon = int(head.action_horizon)
            trained = self.bundle.selected_mode == "trained"
            if trained or getattr(getattr(head, "rtc", None), "enabled", False):
                validate_sampler(self.bundle, head)
            self.rtc_supported = self.action_mode == "abs" and (trained or getattr(head, "supports_rtc", False))
            if self.action_horizon <= 0:
                raise RTCError("RTC_BACKEND_UNAVAILABLE", "Action horizon must be positive")
            validate_policy_contract(self.bundle, quat_order=quat_order, horizon=self.action_horizon,
                                      action_mode=self.action_mode)
            self._rtc_metadata = rtc_metadata(self.bundle)
            self.model_instance_id = str(uuid.uuid4())
            self.session_mode = "off"
            self.off_reason = "sync"
            self._rtc_bootstrap = True
        if use_bf16:
            model = model.to(torch.bfloat16)
        self.model = model.to(device).eval()
        self.device = device

        # Normalization stats. Prefer EXPLICIT input so a deployment need not
        # rely on a file sitting next to the checkpoint:
        #   1) norm_stats dict, if given;
        #   2) stats_path JSON, if given;
        #   3) fall back to model.norm_stats set by the model loader.
        if norm_stats is not None:
            self.model.norm_stats = norm_stats
        elif stats_path is not None and rtc_protocol_version is None:
            self.model.norm_stats = read_dataset_statistics(stats_path)
        if not getattr(self.model, "norm_stats", None):
            raise ValueError(
                "No normalization stats available. Pass `norm_stats` (dict) or "
                "`stats_path` (dataset_statistics.json), or use a `model_loader` "
                "that attaches `model.norm_stats`."
            )

        cfg = self.bundle.config if rtc_protocol_version is not None else getattr(self.model, "config", None)
        data_cfg = cfg.get("datasets", {}).get("vla_data", {}) if hasattr(cfg, "get") else {}
        self.joint_no_clip = data_cfg.get("joint_no_clip", False)
        if type(self.joint_no_clip) is not bool:
            raise ValueError("datasets.vla_data.joint_no_clip must be a boolean")
        self.norm_key = check_unnorm_key(self.model.norm_stats, unnorm_key)
        stats = self.model.norm_stats[self.norm_key]
        self._build_norm_params(stats["state"], stats["action"])

        self._dumper = None
        if dump_dir:
            self._dumper = InferenceDumper(
                dump_dir,
                dump_every=dump_every,
                session_meta={
                    "ckpt_path": ckpt_path,
                    "base_ckpt": base_ckpt,
                    "lora_adapter": lora_adapter,
                    "used_lora": used_lora,
                    "norm_key": self.norm_key,
                    "quat_order": self.quat_order,
                    "right_shoulder_pitch_coords": self.right_shoulder_pitch_coords,
                    "sim_action_layout": self.sim_action_layout,
                    "model_action_layout": self.model_action_layout,
                    "dof_joint_names": DOF_JOINT_NAMES,
                    "host": socket.gethostname(),
                },
            )
            logger.info("Inference dump enabled -> %s (every %d)", dump_dir, dump_every)

        self._live = None
        if live_log:
            if self._dumper is not None:
                live_path = self._dumper.session_dir / "live.jsonl"
            else:
                session = time.strftime("%Y%m%d_%H%M%S") + f"_pid{os.getpid()}"
                base = live_log_dir or "logs/live"
                live_path = Path(base) / session / "live.jsonl"
            self._live = _LiveLogger(live_path)
            logger.info("Live inference logging enabled -> %s", live_path)

    # ------------------------------------------------------------------ stats
    def _build_norm_params(self, state_stats: dict, action_stats: dict) -> None:
        """Remap flat 38-dim raw-source stats to the packed 37/40-dim layout + masks.

        The 6D rotation channel is never q99-normalized (matches training), so its
        slots get identity params (mask False). q99 dims additionally require
        q01 != q99, else they fall back to identity to avoid divide-by-zero.
        """
        s_q01 = np.asarray(state_stats.get("q01", []), dtype=np.float64)
        s_q99 = np.asarray(state_stats.get("q99", []), dtype=np.float64)
        a_q01 = np.asarray(action_stats.get("q01", []), dtype=np.float64)
        a_q99 = np.asarray(action_stats.get("q99", []), dtype=np.float64)
        if s_q01.shape[0] != SRC_STATS_DIM or s_q99.shape[0] != SRC_STATS_DIM:
            raise ValueError(
                f"Expected {SRC_STATS_DIM}D raw state stats, got q01={s_q01.shape} q99={s_q99.shape}"
            )
        if a_q01.shape[0] != SRC_STATS_DIM or a_q99.shape[0] != SRC_STATS_DIM:
            raise ValueError(
                f"Expected {SRC_STATS_DIM}D raw action stats, got q01={a_q01.shape} q99={a_q99.shape}"
            )

        # State (37 dims): rot6d[0:6] not normalized; dof[6:35] and gripper[35:37] q99.
        self.state_q01 = np.zeros(MODEL_STATE_DIM, dtype=np.float64)
        self.state_q99 = np.ones(MODEL_STATE_DIM, dtype=np.float64)
        self.state_mask = np.zeros(MODEL_STATE_DIM, dtype=bool)
        self.state_q01[MS_DOF_SLICE] = s_q01[SRC_DOF_SLICE]
        self.state_q99[MS_DOF_SLICE] = s_q99[SRC_DOF_SLICE]
        self.state_q01[MS_GRIP_SLICE] = s_q01[SRC_GRIP_SLICE]
        self.state_q99[MS_GRIP_SLICE] = s_q99[SRC_GRIP_SLICE]
        self.state_mask[MS_DOF_SLICE] = True
        self.state_mask[MS_GRIP_SLICE] = True
        self.state_mask &= self.state_q01 != self.state_q99

        # Action (40 dims): dp[0:3] q99; rot6d[3:9] not normalized; dof[9:38] q99;
        # gripper[38:40] q99.
        self.action_q01 = np.zeros(MODEL_ACTION_DIM, dtype=np.float64)
        self.action_q99 = np.ones(MODEL_ACTION_DIM, dtype=np.float64)
        self.action_mask = np.zeros(MODEL_ACTION_DIM, dtype=bool)
        self.action_q01[MA_DP_SLICE] = a_q01[SRC_POS_SLICE]
        self.action_q99[MA_DP_SLICE] = a_q99[SRC_POS_SLICE]
        self.action_q01[MA_DOF_SLICE] = a_q01[SRC_DOF_SLICE]
        self.action_q99[MA_DOF_SLICE] = a_q99[SRC_DOF_SLICE]
        self.action_q01[MA_GRIP_SLICE] = a_q01[SRC_GRIP_SLICE]
        self.action_q99[MA_GRIP_SLICE] = a_q99[SRC_GRIP_SLICE]
        self.action_mask[MA_DP_SLICE] = True
        self.action_mask[MA_DOF_SLICE] = True
        self.action_mask[MA_GRIP_SLICE] = True
        self.action_mask &= self.action_q01 != self.action_q99

        logger.info(
            "Norm params ready (key=%s): state q99 dims=%d/%d, action q99 dims=%d/%d "
            "(rot6d channels excluded)",
            self.norm_key,
            int(self.state_mask.sum()),
            MODEL_STATE_DIM,
            int(self.action_mask.sum()),
            MODEL_ACTION_DIM,
        )

    def _clip_mask(self, mask: np.ndarray) -> np.ndarray:
        """Return the bounded axes of a 37D state or 40D action, preserving its scaling mask."""
        if not self.joint_no_clip:
            return mask
        limited = mask.copy()
        joints = {MODEL_STATE_DIM: MS_DOF_SLICE, MODEL_ACTION_DIM: MA_DOF_SLICE}
        limited[joints[mask.size]] = False
        return limited

    def _normalize_masked(
        self,
        raw: np.ndarray, q01: np.ndarray, q99: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        x = np.asarray(raw, dtype=np.float64)
        out = np.array(x, dtype=np.float64)
        denom = q99 - q01
        out[..., mask] = 2.0 * (x[..., mask] - q01[mask]) / denom[mask] - 1.0
        limited = self._clip_mask(mask)
        out[..., limited] = np.clip(out[..., limited], -1.0, 1.0)
        return out.astype(np.float32)

    def _denormalize_masked(
        self,
        norm: np.ndarray, q01: np.ndarray, q99: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        x = np.asarray(norm, dtype=np.float64)
        out = np.array(x, dtype=np.float64)
        denom = q99 - q01
        limited = self._clip_mask(mask)
        out[..., limited] = np.clip(x[..., limited], -1.0, 1.0)
        out[..., mask] = 0.5 * (out[..., mask] + 1.0) * denom[mask] + q01[mask]
        return out.astype(np.float32)

    # ------------------------------------------------------------- sim <-> model
    def _split_sim_state(self, state) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(state, dtype=np.float64).reshape(-1)
        if arr.shape[0] != SIM_STATE_DIM:
            raise ValueError(
                f"state must be shape ({SIM_STATE_DIM},) or (1, {SIM_STATE_DIM}), "
                f"got {np.asarray(state).shape}"
            )
        pos = arr[SIM_POS_SLICE].copy()
        quat = arr[SIM_QUAT_SLICE].copy()
        dof = arr[SIM_DOF_SLICE].copy()
        grip = arr[SIM_GRIP_SLICE].copy()
        quat_wxyz = quat if self.quat_order == "wxyz" else quat[[3, 0, 1, 2]]
        return pos, quat_wxyz, dof, grip

    def _flip_shoulder_pitch_dof(self, dof: np.ndarray) -> np.ndarray:
        out = np.array(dof, dtype=np.float64, copy=True)
        out[..., RIGHT_SHOULDER_PITCH_DOF_INDEX] *= -1.0
        return out

    def _sim_to_model_raw_state(self, pos, quat_wxyz, dof, grip) -> np.ndarray:
        """Build the raw (un-normalized) 37-dim model state from sim components."""
        if self.right_shoulder_pitch_coords == "sim":
            dof = self._flip_shoulder_pitch_dof(dof)
        rot6d = encode_local_rotation(np.asarray(quat_wxyz, dtype=np.float64).reshape(1, 4))[0]
        model_state = np.concatenate(
            [
                np.asarray(rot6d, dtype=np.float64).reshape(6),
                np.asarray(dof, dtype=np.float64).reshape(DOF_DIM),
                np.asarray(grip, dtype=np.float64).reshape(GRIPPER_DIM),
            ],
            axis=0,
        )
        return model_state.astype(np.float32)

    def _prepare_model_state(self, raw_model_state: np.ndarray) -> np.ndarray:
        norm = self._normalize_masked(
            raw_model_state, self.state_q01, self.state_q99, self.state_mask
        )
        return norm.reshape(1, MODEL_STATE_DIM).astype(np.float32)

    def _decode_actions_to_sim(
        self,
        model_actions: np.ndarray,
        pos_ref: np.ndarray,
        quat_ref_wxyz: np.ndarray,
    ) -> np.ndarray:
        """Decode denormalized 40-dim model actions to executable 38-dim sim actions."""
        model_actions = np.asarray(model_actions, dtype=np.float64)
        dp = model_actions[:, MA_DP_SLICE]
        rot6d = model_actions[:, MA_ROT6D_SLICE]
        dof = model_actions[:, MA_DOF_SLICE]
        grip = model_actions[:, MA_GRIP_SLICE]

        R_ref = quat_wxyz_to_mat(np.asarray(quat_ref_wxyz, dtype=np.float64).reshape(1, 4))[0]
        R_yaw = yaw_aligned_frame(R_ref)
        p_ref = np.asarray(pos_ref, dtype=np.float64).reshape(3)
        p_hat, R_hat = decode_local_root(dp, rot6d, p_ref, R_yaw)
        quat_hat_wxyz = rotmat_to_quat_wxyz(R_hat)  # (T, 4)

        if self.right_shoulder_pitch_coords == "sim":
            dof = self._flip_shoulder_pitch_dof(dof)

        quat_out = (
            quat_hat_wxyz if self.quat_order == "wxyz" else quat_hat_wxyz[:, [1, 2, 3, 0]]
        )
        sim_actions = np.concatenate(
            [
                p_hat.astype(np.float64),
                quat_out.astype(np.float64),
                dof.astype(np.float64),
                grip.astype(np.float64),
            ],
            axis=1,
        )
        return sim_actions.astype(np.float32)

    def rtc_capabilities(self) -> dict:
        if self.rtc_protocol_version == 2:
            return dict(self._rtc_metadata)
        return {
            "version": 1, "supported": self.rtc_supported,
            "previous_action_dim": SIM_STATE_DIM,
            "action_modes": ["abs"] if self.rtc_supported else [],
        }

    def _encode_rtc_history(self, previous, pos, quat_wxyz):
        """Convert absolute commands to normalized actions relative to this observation."""
        quat = previous[:, SIM_QUAT_SLICE]
        if self.quat_order == "xyzw":
            quat = quat[:, [3, 0, 1, 2]]
        if (np.linalg.norm(quat, axis=-1) < 1e-6).any():
            raise RTCError("INVALID_PREFIX", "RTC history has a degenerate quaternion")
        dp, rot6d, _, _ = encode_local_root_from_reference(
            previous[:, SIM_POS_SLICE], quat, pos, quat_wxyz,
        )
        dof = previous[:, SIM_DOF_SLICE]
        if self.right_shoulder_pitch_coords == "sim":
            dof = self._flip_shoulder_pitch_dof(dof)
        raw = np.concatenate([dp, rot6d, dof, previous[:, SIM_GRIP_SLICE]], axis=-1)
        normalized = self._normalize_masked(raw, self.action_q01, self.action_q99, self.action_mask)
        unclipped = raw.copy()
        mask = self.action_mask
        unclipped[:, mask] = 2 * (raw[:, mask] - self.action_q01[mask]) / (
            self.action_q99[mask] - self.action_q01[mask]
        ) - 1
        clip_delta = np.maximum(np.abs(unclipped[:, self._clip_mask(mask)]) - 1, 0)
        return normalized, clip_delta

    def _prepare_rtc(self, context, request_id, pos, quat_wxyz):
        """Convert valid absolute history into this observation's model frame."""
        status = {"version": 1, "applied": False, "reason": "disabled"}
        if context is None:
            return None, status
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("RTC requires a nonempty string request_id")
        if not isinstance(context, dict):
            raise ValueError("rtc must be an object")
        required = {"version", "previous_actions", "delay_steps", "max_guidance_weight"}
        if set(context) != required:
            raise ValueError(f"rtc fields must be exactly {sorted(required)}")
        if type(context["version"]) is not int or context["version"] != 1:
            raise ValueError("unsupported rtc version")
        validate_sampler(self.bundle, self.model.action_model)
        if not self.rtc_supported:
            raise RTCError("RTC_BACKEND_UNAVAILABLE", "RTC requires a flow-matching action head with absolute actions")
        delay = context["delay_steps"]
        maximum = context["max_guidance_weight"]
        if type(delay) is not int or delay < 0:
            raise ValueError("rtc.delay_steps must be a nonnegative integer")
        if type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("rtc.max_guidance_weight must be finite and positive")
        previous = np.asarray(context["previous_actions"], dtype=np.float64)
        if previous.shape == (0,):
            previous = previous.reshape(0, SIM_STATE_DIM)
        if previous.ndim != 2 or previous.shape[1] != SIM_STATE_DIM:
            raise ValueError("rtc.previous_actions must have shape [L,38]")
        length = len(previous)
        if length > self.action_horizon or not np.isfinite(previous).all():
            raise ValueError("RTC history must be finite with L <= model horizon")
        if length == 0:
            status["reason"] = "disabled_no_history"
            return None, status
        if delay >= length:
            raise ValueError("RTC history does not cover delay_steps; rebuild context")
        normalized, clip_delta = self._encode_rtc_history(previous, pos, quat_wxyz)
        previous_model = np.zeros((1, self.action_horizon, MODEL_ACTION_DIM), dtype=np.float32)
        previous_model[0, :length] = normalized
        from posttrain.model.rtc import prefix_weights

        weights = prefix_weights(delay, length, self.action_horizon).numpy()
        status.update({
            "reason": "pending", "delay_steps": delay, "valid_length": length,
            "max_guidance_weight": maximum,
            "clip_max_delta": float(clip_delta.max()) if clip_delta.size else 0.0,
            "clip_count": int(np.count_nonzero(clip_delta)),
        })
        return {"previous": previous_model, "weights": weights,
                "max_guidance_weight": maximum}, status

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _validate_image(image: Any) -> None:
        if not isinstance(image, np.ndarray):
            return
        if image.ndim != 3 or image.shape[2] not in (1, 3, 4):
            raise ValueError(
                "image must be HxWxC with C in {1,3,4}; "
                f"got shape={image.shape}"
            )
        if image.dtype == np.uint8:
            return
        if np.issubdtype(image.dtype, np.floating):
            finite = image[np.isfinite(image)]
            if finite.size and (float(finite.min()) < 0.0 or float(finite.max()) > 1.0):
                raise ValueError(
                    "float image input must be normalized to [0, 1]. "
                    "Use uint8 HxWxC images in request payloads."
                )
            return
        raise ValueError(f"image dtype must be uint8 or float in [0,1], got {image.dtype}")

    @classmethod
    def _collect_images(cls, obs: dict, image_value=None) -> list:
        if image_value is None:
            image_value = obs.get("image", obs.get(IMAGE_KEY))
        if image_value is None:
            raise ValueError("image is required (key 'image' or 'observation/image')")
        images = list(image_value) if isinstance(image_value, (list, tuple)) else [image_value]
        for image in images:
            cls._validate_image(image)
        return images

    def reset(self, payload: dict | None = None) -> dict:
        if self.rtc_protocol_version == 2 and payload is not None:
            validate_session_config(payload, self._rtc_metadata)
            if payload["rtc_mode"] != "off":
                validate_sampler(self.bundle, self.model.action_model)
                if not self.rtc_supported:
                    raise RTCError("RTC_BACKEND_UNAVAILABLE", "RTC requires a flow-matching action head with absolute actions")
            self._rtc_bootstrap = True
            self.session_mode = payload["rtc_mode"]
            self.off_reason = payload.get("off_reason")
        return {"ok": True, "ready": True}

    def _empty_response(self, reason: str) -> dict:
        empty_sim = np.empty((0, SIM_STATE_DIM), dtype=np.float32)
        empty_model = np.empty((0, MODEL_ACTION_DIM), dtype=np.float32)
        return {
            "ready": False,
            "reason": reason,
            "actions": empty_sim,
            "model_actions": empty_model.copy(),
            "normalized_actions": empty_model.copy(),
            "action_layout": self.sim_action_layout,
            "model_action_layout": self.model_action_layout,
            "quat_order": self.quat_order,
            "norm_key": self.norm_key,
            "right_shoulder_pitch_coords": self.right_shoulder_pitch_coords,
            "sim_action_dim": SIM_STATE_DIM,
            "model_action_dim": MODEL_ACTION_DIM,
            "model_state_dim": MODEL_STATE_DIM,
            "action_horizon": self.action_horizon,
        }

    @staticmethod
    def _state_ready(pos, quat_wxyz, dof, grip) -> tuple[bool, str | None]:
        for name, part in (("pos", pos), ("quat", quat_wxyz), ("dof", dof), ("grip", grip)):
            if not np.isfinite(np.asarray(part)).all():
                return False, f"non_finite_{name}"
        if np.linalg.norm(np.asarray(quat_wxyz, dtype=np.float64)) < 1e-6:
            return False, "degenerate_quaternion"
        return True, None

    def predict_action(self, payload: dict | None = None, **kwargs) -> dict:
        obs = payload if isinstance(payload, dict) else dict(kwargs)
        if "rtc" in obs and (self.rtc_protocol_version is None or
                             (self.rtc_protocol_version == 2 and self.session_mode == "off")):
            raise RTCError("RTC_MODE_MISMATCH", "Enable an RTC session to supply RTC history")
        request_id = obs.get("request_id", "default")
        examples = obs.get("examples")
        if examples is not None:
            sample_in = examples[0] if isinstance(examples, (list, tuple)) else examples
            images = self._collect_images(sample_in, sample_in.get("image"))
            lang = sample_in.get("lang", "")
            state = sample_in.get("state")
        else:
            images = self._collect_images(obs)
            lang = obs.get("lang", obs.get(PROMPT_KEY, ""))
            state = obs.get("state", obs.get(STATE_KEY))

        if state is None:
            raise ValueError("state is required (key 'state' or 'observation/state')")
        if not isinstance(lang, str):
            lang = "" if lang is None else str(lang)

        pos, quat_wxyz, dof, grip = self._split_sim_state(state)
        raw_model_state = self._sim_to_model_raw_state(pos, quat_wxyz, dof, grip)
        model_state = self._prepare_model_state(raw_model_state)

        ready, reason = self._state_ready(pos, quat_wxyz, dof, grip)
        if self._dumper is not None:
            self._dumper.dump_request(
                request_id=request_id,
                payload_keys=list(obs.keys()),
                state_client=np.asarray(state, dtype=np.float32).reshape(-1),
                state_raw=raw_model_state,
                state_model=model_state,
                lang=lang,
                images=images,
                extra_meta={
                    "quat_order": self.quat_order,
                    "right_shoulder_pitch_coords": self.right_shoulder_pitch_coords,
                    "state_ready": ready,
                    "state_not_ready_reason": reason,
                },
            )
        if not ready:
            if self.rtc_protocol_version == 2 and self.session_mode != "off":
                validate_prefix(obs.get("rtc"), self.session_mode, horizon=self.action_horizon,
                                max_prefix_steps=self._rtc_metadata["max_prefix_steps"], bootstrap=self._rtc_bootstrap)
            logger.warning(
                "State not ready; skipping inference (reason=%s request_id=%s)",
                reason,
                request_id,
            )
            response = self._empty_response(reason or "not_ready")
            if self.rtc_protocol_version is not None:
                response["action_mode"] = self.action_mode
                if self.rtc_protocol_version == 2:
                    response.update(actions_start_step=0, rtc={"version": 2, "mode": self.session_mode,
                        "applied": False, "reason": "invalid_observation", "prefix_steps": 0,
                        "clip_count": 0, "clip_max_delta": 0.0})
                else:
                    response.update(request_id=request_id, rtc={"version": 1, "applied": False,
                                    "reason": "invalid_observation"})
            return response

        sampler_kwargs = {}
        committed = None
        if self.rtc_protocol_version == 2:
            sampler_kwargs, rtc_status, committed = prepare_sampler(self, obs.get("rtc"), pos, quat_wxyz)
            if committed is not None:
                sampler_kwargs["empty_prefix_from_dim"] = MA_GRIP_SLICE.start
        elif self.rtc_protocol_version == 1:
            rtc, rtc_status = self._prepare_rtc(obs.get("rtc"), obs.get("request_id"), pos, quat_wxyz)
            if rtc is not None:
                sampler_kwargs["rtc"] = rtc
        if (self.rtc_protocol_version is not None and self.bundle.selected_mode == "inference"
                and getattr(self.model.action_model, "supports_rtc", False)):
            sampler_kwargs["rtc_legacy"] = True
        sample = {"image": images, "lang": lang, "state": model_state}
        t0 = time.perf_counter()
        output = self.model.predict_action(examples=[sample], **sampler_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        normalized_actions = np.asarray(output["normalized_actions"], dtype=np.float32)
        if normalized_actions.ndim == 3:
            if normalized_actions.shape[0] != 1:
                raise ValueError(
                    "single-sample inference returned multiple action chunks: "
                    f"{normalized_actions.shape}"
                )
            normalized_actions = normalized_actions[0]
        if normalized_actions.ndim != 2 or normalized_actions.shape[1] != MODEL_ACTION_DIM:
            raise ValueError(
                f"normalized actions must have shape (horizon, {MODEL_ACTION_DIM}), "
                f"got {normalized_actions.shape}"
            )

        if self.rtc_protocol_version is not None:
            if len(normalized_actions) != self.action_horizon or not np.isfinite(normalized_actions).all():
                raise ValueError("model returned wrong horizon or non-finite actions")
            if self.rtc_protocol_version == 1 and "rtc" in sampler_kwargs:
                rtc_status.update(applied=True, reason="applied")
        model_actions = self._denormalize_masked(
            normalized_actions, self.action_q01, self.action_q99, self.action_mask
        )
        sim_actions = self._decode_actions_to_sim(model_actions, pos, quat_wxyz)
        if committed is not None:
            # Keep every queued command exact. The fresh gripper plan starts at the splice.
            sim_actions[:len(committed)] = committed

        response = {
            "ready": True,
            "actions": sim_actions,
            "model_actions": model_actions,
            "normalized_actions": normalized_actions,
            "action_layout": self.sim_action_layout,
            "model_action_layout": self.model_action_layout,
            "quat_order": self.quat_order,
            "norm_key": self.norm_key,
            "right_shoulder_pitch_coords": self.right_shoulder_pitch_coords,
            "sim_action_dim": SIM_STATE_DIM,
            "model_action_dim": MODEL_ACTION_DIM,
            "model_state_dim": MODEL_STATE_DIM,
            "action_horizon": self.action_horizon,
        }

        if self.rtc_protocol_version is not None:
            response.update(rtc=rtc_status, action_mode=self.action_mode, latency_ms=round(latency_ms, 2))
            if self.rtc_protocol_version == 2:
                response["actions_start_step"] = 0
                self._rtc_bootstrap = False
            else:
                response["request_id"] = request_id
        if self._dumper is not None:
            self._dumper.dump_step(
                request_id=request_id,
                payload_keys=list(obs.keys()),
                state_client=np.asarray(state, dtype=np.float32).reshape(-1),
                state_raw=raw_model_state,
                state_model=model_state,
                lang=lang,
                images=images,
                response_data=response,
                extra_meta={
                    "quat_order": self.quat_order,
                    "right_shoulder_pitch_coords": self.right_shoulder_pitch_coords,
                    "state_ready": True,
                },
            )
        if self._live is not None:
            self._live.log_step(
                request_id=request_id,
                lang=lang,
                sim_state=np.asarray(state, dtype=np.float32).reshape(-1),
                normalized_actions=normalized_actions,
                sim_actions=sim_actions,
                latency_ms=latency_ms,
            )

        logger.info(
            "Inference response ready request_id=%s sim_actions=%s model_actions=%s "
            "latency_ms=%.2f",
            request_id,
            sim_actions.shape,
            model_actions.shape,
            latency_ms,
        )
        return response


class _LiveLogger:
    """Concise live logger for predicted actions (root pose + gripper)."""

    def __init__(self, jsonl_path, to_console: bool = True) -> None:
        import json

        self._json = json
        self.jsonl_path = Path(jsonl_path)
        self.to_console = to_console
        self._counter = 0
        self._fh = None
        try:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.jsonl_path, "a", buffering=1)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("_LiveLogger could not open %s: %s", self.jsonl_path, e)

    @staticmethod
    def _round(arr, n: int = 4) -> list:
        return [round(float(v), n) for v in np.asarray(arr).reshape(-1)]

    def log_step(
        self,
        *,
        request_id: str,
        lang,
        sim_state,
        normalized_actions,
        sim_actions,
        latency_ms: float | None = None,
    ) -> None:
        try:
            idx = self._counter
            self._counter += 1
            ss = np.asarray(sim_state, dtype=np.float64).reshape(-1)
            na = np.asarray(normalized_actions, dtype=np.float64)
            sa = np.asarray(sim_actions, dtype=np.float64)
            record = {
                "step": idx,
                "request_id": request_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "lang": str(lang),
                "state_pos": self._round(ss[SIM_POS_SLICE]),
                "state_quat": self._round(ss[SIM_QUAT_SLICE]),
                "norm_abs_mean": round(float(np.mean(np.abs(na))), 6),
                "norm_abs_max": round(float(np.max(np.abs(na))), 6),
                "action_shape": list(sa.shape),
            }
            if sa.ndim == 2 and sa.shape[0] >= 1:
                record["action_pos_first"] = self._round(sa[0, SIM_POS_SLICE])
                record["action_pos_last"] = self._round(sa[-1, SIM_POS_SLICE])
            if latency_ms is not None:
                record["latency_ms"] = round(float(latency_ms), 2)
            if self.to_console:
                ts = time.strftime("%H:%M:%S")
                lat = f" | {record['latency_ms']}ms" if latency_ms is not None else ""
                pos_first = record.get("action_pos_first", [])
                line = (
                    f"{ts} [VLA LIVE #{idx} req={request_id}] lang={str(lang)!r} | "
                    f"state pos={record['state_pos']} quat={record['state_quat']} | "
                    f"act pos0={pos_first} | "
                    f"|a|mean={record['norm_abs_mean']:.4f} max={record['norm_abs_max']:.4f}"
                    f"{lat}"
                )
                print(line, file=sys.stderr, flush=True)
            if self._fh is not None:
                self._fh.write(self._json.dumps(record, default=str) + "\n")
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("live log_step failed (request_id=%s): %s", request_id, e)
