# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0

"""Serve synchronous Awaken-HI predictions to Awaken-Mark's T800 WebSocket client."""

import argparse
import hashlib
import json
import random
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch
from numpy.typing import NDArray
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from posttrain.server import HumanoidPolicy, load_model
from posttrain.server.humanoid_policy import ACTION_HORIZON, SIM_STATE_DIM

from .protocol import (
    HZ,
    IMAGE_SHAPE,
    SEED_NAMESPACE,
    action_chunk,
    decode_array,
    metadata,
)


@torch.inference_mode()
def predict(policy: HumanoidPolicy, request: dict[str, Any]) -> NDArray[np.float32]:
    """Map one left RGB image, absolute [38] state and prompt to [50,38] world-frame actions."""
    images, state, lang = request.get("image"), request.get("state"), request.get("lang")
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], np.ndarray):
        raise ValueError("Expected one head_left RGB image in a list")
    if images[0].shape != IMAGE_SHAPE or images[0].dtype != np.uint8 or not isinstance(lang, str):
        raise ValueError("Expected uint8[224,224,3] and a string instruction")
    if (
        not isinstance(state, np.ndarray)
        or state.shape != (SIM_STATE_DIM,)
        or state.dtype != np.float32
        or not np.isfinite(state).all()
    ):
        raise ValueError("Expected a finite float32[38] state")
    result = policy.predict_action(image=images, state=state, lang=lang)
    if not result["ready"]:
        raise ValueError(f"Policy is not ready: {result.get('reason')}")
    return action_chunk(result["actions"], binarize_hands=True)


@contextmanager
def _seeded_draw(seed: int, device: torch.device) -> Iterator[None]:
    """Isolate a reproducible evaluation draw from other clients, including on failure."""
    py_state, np_state = random.getstate(), np.random.get_state()
    cuda = device.type == "cuda"
    with torch.random.fork_rng(devices=[device] if cuda else []):
        try:
            random.seed(seed)
            np.random.seed(seed & 0xFFFFFFFF)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


class Session:
    """Track optional seeded evaluation on one connection. Ordinary clients infer immediately."""

    def __init__(self, policy: HumanoidPolicy) -> None:
        self.policy = policy
        self.seed: int | None = None
        self.episode: int | None = None
        self.index = 0

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        """Handle reset or synchronous inference. A reset binds future calls to that episode."""
        if "rtc" in request:
            raise ValueError("RTC is disabled. Omit the rtc field for synchronous inference.")
        kind = request.get("type")
        episode = request.get("episode_index")
        if kind == "reset":
            seed = request.get("seed")
            if type(seed) is not int or type(episode) is not int or episode < 0:
                raise ValueError("reset requires an integer seed and a non-negative episode_index")
            self.policy.reset({"seed": seed, "episode_index": episode})
            self.seed, self.episode, self.index = seed, episode, 0
            return {"type": "reset_result", "seed": seed, "episode_index": episode}
        if kind != "infer":
            raise ValueError("Expected infer or reset")
        if request.get("model_action_dt", 1 / HZ) != 1 / HZ:
            raise ValueError("Expected model_action_dt=1/30")
        if self.seed is None and episode is None:
            return {"type": "inference_result", "data": {"actions": predict(self.policy, request).tolist()}}
        if type(episode) is not int or episode != self.episode:
            raise ValueError("Reset this episode before inference")
        return self._evaluate(request)

    def _evaluate(self, request: dict[str, Any]) -> dict[str, Any]:
        digest = hashlib.sha256(f"{SEED_NAMESPACE}:{self.seed}:{self.index}".encode()).digest()
        draw = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
        with _seeded_draw(draw, torch.device(self.policy.device)):
            actions = predict(self.policy, request)
        checksum = hashlib.sha256(actions.tobytes()).hexdigest()
        trace = {
            "policy_seed": self.seed,
            "draw_seed": draw,
            "inference_index": self.index,
            "reset": self.index == 0,
            "action_sha256": checksum,
            "native_action_sha256": checksum,
        }
        self.index += 1
        return {
            "type": "inference_result",
            "data": {"actions": actions.tolist()},
            "episode_index": self.episode,
            "eval_trace": trace,
        }


def connection_handler(
    policy: HumanoidPolicy, description: dict[str, Any]
) -> Callable[[ServerConnection], None]:
    """Share one model across connections and serialize its RNG and inference calls."""
    handshake = json.dumps(description, allow_nan=False)
    lock = threading.Lock()

    def handle(ws: ServerConnection) -> None:
        session = Session(policy)
        try:
            ws.send(handshake)
            for message in ws:
                request_id = None
                try:
                    if not isinstance(message, bytes):
                        raise ValueError("Expected a binary MessagePack request")
                    request = msgpack.unpackb(message, raw=False, object_hook=decode_array)
                    if (
                        not isinstance(request, dict)
                        or not isinstance(request.get("request_id"), str)
                        or not request["request_id"]
                    ):
                        raise ValueError("Expected a request map with a nonempty request_id")
                    request_id = request["request_id"]
                    # RNG state and the policy are shared across connection threads.
                    with lock:
                        response = session.handle(request)
                    response["ok"] = True
                except (ValueError, TypeError, msgpack.UnpackException) as exc:
                    response = {"ok": False, "error": str(exc)}
                ws.send(json.dumps(dict(response, request_id=request_id), allow_nan=False))
        except ConnectionClosed:
            pass

    return handle


def main() -> None:
    """Load a full checkpoint and listen on a trusted interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="Run containing final_model/pytorch_model.pt")
    source.add_argument("--checkpoint", type=Path, help="Intermediate, final or exported checkpoint")
    parser.add_argument("--base-vlm", help="Override Qwen3-VL-2B-Instruct directory or HF model ID")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19300)
    args = parser.parse_args()
    checkpoint = args.checkpoint or args.run_dir / "final_model/pytorch_model.pt"
    loader = partial(
        load_model, base_vlm=args.base_vlm, overrides=["framework.qwenvl.attn_implementation=sdpa"]
    )
    policy = HumanoidPolicy(str(checkpoint), device=args.device, use_bf16=False, model_loader=loader)
    if policy.model.action_model.action_horizon != ACTION_HORIZON:
        parser.error("Awaken-Mark requires a 50-step checkpoint")
    data_cfg = policy.model.config.datasets.vla_data
    if (
        data_cfg.get("action_mode", "abs") not in ("abs", "absolute")
        or data_cfg.get("stats_profile", "local_root") != "local_root"
    ):
        parser.error("Expected an absolute, local_root checkpoint")
    handler = connection_handler(policy, metadata(checkpoint, joint_no_clip=policy.joint_no_clip))
    with serve(handler, args.host, args.port, compression=None) as server:
        port = server.socket.getsockname()[1]
        print(f"Ready on ws://{args.host}:{port} (joint_no_clip={policy.joint_no_clip})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
