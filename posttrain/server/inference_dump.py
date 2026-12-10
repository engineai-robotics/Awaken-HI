"""Opt-in inference dump utility.

Records, per inference step, the inputs the policy received and the outputs it
produced, so a server/client closed loop can be debugged offline (record then
replay).

Design notes:
  - Fully opt-in: only instantiated when ``dump_dir`` is provided. When unused
    there is zero overhead and zero behaviour change in the policy.
  - Fail-safe: dumping never raises. Any I/O or serialization error is logged at
    WARNING level and the inference response is returned untouched.
  - Side-channel only: writes files to disk, never mutates the response.

Directory layout (one session per server run)::

    {dump_dir}/{session_id}/
        session_meta.json
        000000/
            meta.json
            lang.txt
            state_client.npy   state_raw.npy   state_model.npy
            image_00.npy       image_00.png
            normalized_actions_online.npy
            response_meta.json
        000001/
        ...
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np

try:  # PIL is optional; degrade gracefully if absent.
    from PIL import Image
except Exception:  # pragma: no cover - defensive
    Image = None

logger = logging.getLogger(__name__)


class InferenceDumper:
    """Writes per-step inference inputs/outputs under a per-run session dir."""

    def __init__(
        self,
        dump_dir: str,
        dump_every: int = 1,
        session_id: str | None = None,
        session_meta: dict | None = None,
    ) -> None:
        if dump_every < 1:
            raise ValueError(f"dump_every must be >= 1, got {dump_every}")
        self.dump_every = dump_every
        if session_id is None:
            session_id = time.strftime("%Y%m%d_%H%M%S") + f"_pid{os.getpid()}"
        self.session_id = session_id
        self.session_dir = Path(dump_dir) / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._counter = 0

        meta = dict(session_meta or {})
        meta.setdefault("session_id", session_id)
        meta["start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        meta["dump_every"] = dump_every
        try:
            (self.session_dir / "session_meta.json").write_text(
                json.dumps(meta, indent=2, default=str)
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to write session_meta.json: %s", e)

    @staticmethod
    def _save_npy(path: Path, arr) -> dict:
        a = np.asarray(arr)
        if a.dtype == object:
            a = np.asarray(arr, dtype=np.float32)
        np.save(path, a)
        return {"shape": list(a.shape), "dtype": str(a.dtype)}

    def _save_images(self, step_dir: Path, meta: dict, images, stage: str) -> None:
        img_list = images if isinstance(images, (list, tuple)) else [images]
        meta["num_images"] = len(img_list)
        for i, img in enumerate(img_list):
            arr = np.asarray(img)
            meta["arrays"][f"image_{i:02d}"] = self._save_npy(step_dir / f"image_{i:02d}.npy", arr)
            if Image is not None and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
                try:
                    Image.fromarray(arr).save(step_dir / f"image_{i:02d}.png")
                except Exception as e:  # pragma: no cover - defensive
                    logger.warning("Failed to write %s image_%02d.png: %s", stage, i, e)

    def _save_states(
        self, step_dir: Path, meta: dict, state_client, state_raw, state_model
    ) -> None:
        for name, value in (
            ("state_client", state_client),
            ("state_raw", state_raw),
            ("state_model", state_model),
        ):
            meta["arrays"][name] = self._save_npy(
                step_dir / f"{name}.npy", np.asarray(value, dtype=np.float32).reshape(-1)
            )

    def dump_request(
        self,
        *,
        request_id: str,
        payload_keys: list,
        state_client,
        state_raw,
        state_model,
        lang,
        images,
        extra_meta: dict | None = None,
    ):
        """Dump inference inputs before model execution. Never raises."""
        try:
            idx = self._counter
            if idx % self.dump_every != 0:
                return None

            step_dir = self.session_dir / f"{idx:06d}"
            step_dir.mkdir(parents=True, exist_ok=True)

            meta: dict = {
                "step": idx,
                "stage": "pre_inference",
                "request_id": request_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "payload_keys": list(payload_keys),
                "arrays": {},
            }

            (step_dir / "lang.txt").write_text(str(lang))
            self._save_states(step_dir, meta, state_client, state_raw, state_model)
            self._save_images(step_dir, meta, images, stage="pre")

            if extra_meta:
                meta["extra_meta"] = extra_meta

            (step_dir / "pre_meta.json").write_text(json.dumps(meta, indent=2, default=str))
            return step_dir
        except Exception as e:
            logger.warning("dump_request failed (request_id=%s): %s", request_id, e)
            return None

    def dump_step(
        self,
        *,
        request_id: str,
        payload_keys: list,
        state_client,
        state_raw,
        state_model,
        lang,
        images,
        response_data: dict,
        extra_meta: dict | None = None,
    ):
        """Dump one inference step. Never raises; returns the step dir or None."""
        try:
            idx = self._counter
            self._counter += 1
            if idx % self.dump_every != 0:
                return None

            step_dir = self.session_dir / f"{idx:06d}"
            step_dir.mkdir(parents=True, exist_ok=True)

            meta: dict = {
                "step": idx,
                "request_id": request_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "payload_keys": list(payload_keys),
                "arrays": {},
            }

            (step_dir / "lang.txt").write_text(str(lang))
            self._save_states(step_dir, meta, state_client, state_raw, state_model)
            self._save_images(step_dir, meta, images, stage="post")

            scalar_resp: dict = {}
            for key, val in (response_data or {}).items():
                if isinstance(val, np.ndarray):
                    # Online arrays keep an explicit suffix so a replay pass can
                    # write its own arrays next to them without overwriting.
                    name = f"{key}_online" if key == "normalized_actions" else key
                    meta["arrays"][name] = self._save_npy(step_dir / f"{name}.npy", val)
                else:
                    scalar_resp[key] = val

            if extra_meta:
                meta["extra_meta"] = extra_meta

            (step_dir / "response_meta.json").write_text(
                json.dumps(scalar_resp, indent=2, default=str)
            )
            (step_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
            return step_dir
        except Exception as e:
            logger.warning("dump_step failed (request_id=%s): %s", request_id, e)
            return None
