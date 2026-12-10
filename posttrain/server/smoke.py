#!/usr/bin/env python3
"""Real-checkpoint smoke test for the policy service.

Loads a checkpoint, then exercises ``ping`` -> ``reset`` -> ``infer`` with a
dummy observation in both the RPC and the legacy flat request form.

Usage::

    python -m posttrain.server.smoke \\
        --ckpt_path /abs/path/checkpoints/steps_30000_pytorch_model.pt \\
        --device cuda --use_bf16 --right_shoulder_pitch_coords model

Exit code 0 on SMOKE PASS, 1 on SMOKE FAIL (with traceback).
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

import numpy as np

from posttrain.server.humanoid_policy import (
    ACTION_HORIZON,
    IMAGE_KEY,
    MODEL_ACTION_DIM,
    MODEL_STATE_DIM,
    PROMPT_KEY,
    SIM_QUAT_SLICE,
    SIM_STATE_DIM,
    STATE_KEY,
)
from posttrain.server.service import ENV_NAME, PolicyService
from posttrain.server.websocket_server import add_model_config_args, build_model_loader


def _dummy_state() -> np.ndarray:
    """A finite 38-dim sim state with a unit wxyz quaternion (w=1)."""
    state = np.zeros(SIM_STATE_DIM, dtype=np.float32)
    state[3] = 1.0  # root_quat wxyz -> [1, 0, 0, 0]
    return state


def _assert_infer_envelope(resp: dict, form: str) -> np.ndarray:
    assert isinstance(resp, dict), f"[{form}] response is not a dict: {type(resp)}"
    assert resp.get("ok") is True, f"[{form}] infer not ok: {resp.get('error')}"
    assert resp.get("status") == "ok", f"[{form}] unexpected status: {resp.get('status')}"
    assert resp.get("type") == "inference_result", f"[{form}] unexpected type: {resp.get('type')}"
    data = resp.get("data")
    assert isinstance(data, dict), f"[{form}] missing data envelope"
    assert data.get("ready") is True, f"[{form}] inference not ready: {data.get('reason')}"

    sim_actions = np.asarray(data["actions"])
    model_actions = np.asarray(data["model_actions"])
    assert sim_actions.shape == (ACTION_HORIZON, SIM_STATE_DIM), (
        f"[{form}] unexpected sim actions shape {sim_actions.shape}"
    )
    assert model_actions.shape == (ACTION_HORIZON, MODEL_ACTION_DIM), (
        f"[{form}] unexpected model actions shape {model_actions.shape}"
    )
    assert np.isfinite(sim_actions).all(), f"[{form}] sim actions contain non-finite values"
    quat_norms = np.linalg.norm(sim_actions[:, SIM_QUAT_SLICE], axis=1)
    assert np.allclose(quat_norms, 1.0, atol=1e-3), (
        f"[{form}] decoded quaternions not unit-norm: "
        f"min={quat_norms.min():.4f} max={quat_norms.max():.4f}"
    )
    return sim_actions


def run_smoke(args) -> int:
    service = PolicyService(
        checkpoint_path=args.ckpt_path,
        device=args.device,
        use_bf16=args.use_bf16,
        quat_order=args.quat_order,
        right_shoulder_pitch_coords=args.right_shoulder_pitch_coords,
        unnorm_key=args.unnorm_key,
        stats_path=args.stats_path,
        live_log=True,
        model_loader=build_model_loader(args),
    )

    md = service.get_metadata()
    print("METADATA:", md)
    assert md["env"] == ENV_NAME, f"unexpected env: {md['env']}"
    assert md["sim_action_dim"] == SIM_STATE_DIM, md
    assert md["model_action_dim"] == MODEL_ACTION_DIM, md
    assert md["model_state_dim"] == MODEL_STATE_DIM, md
    assert md["action_horizon"] == ACTION_HORIZON, md

    ping = service.handle({"__rpc__": "ping", "request_id": "smoke-ping"})
    assert ping.get("ok") is True and ping.get("type") == "ping", f"ping failed: {ping}"

    reset = service.handle({"__rpc__": "reset", "request_id": "smoke-reset"})
    assert reset.get("ok") is True and reset.get("type") == "reset", f"reset failed: {reset}"

    image = np.zeros((224, 224, 3), dtype=np.uint8)
    state = _dummy_state()

    rpc_req = {
        "__rpc__": "infer",
        "request_id": "smoke-rpc",
        "payload": {IMAGE_KEY: image, STATE_KEY: state, PROMPT_KEY: "smoke"},
    }
    sim_actions_rpc = _assert_infer_envelope(service.handle(rpc_req), "rpc")

    flat_req = {
        "type": "infer",
        "request_id": "smoke-flat",
        "image": [image],
        "lang": "smoke",
        "state": state,
    }
    sim_actions_flat = _assert_infer_envelope(service.handle(flat_req), "flat")

    assert service.handle({"__rpc__": "reset"}).get("ok") is True, "post-infer reset failed"
    _assert_infer_envelope(service.handle(rpc_req), "rpc-after-reset")

    bad = service.handle({"__rpc__": "does_not_exist"})
    assert bad.get("ok") is False and bad.get("status") == "error", f"bad rpc not handled: {bad}"

    print(
        "SMOKE PASS:",
        "sim_actions", sim_actions_rpc.shape,
        "| flat_actions", sim_actions_flat.shape,
        "| env", md["env"],
        "| norm_key", md["norm_key"],
        "| used_lora", md["used_lora"],
    )
    return 0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Policy service real-checkpoint smoke test.")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--quat_order", type=str, default="wxyz", choices=["wxyz", "xyzw"])
    parser.add_argument(
        "--right_shoulder_pitch_coords", type=str, default="model", choices=["model", "sim"]
    )
    parser.add_argument("--unnorm_key", type=str, default=None)
    parser.add_argument(
        "--stats_path",
        type=str,
        default=None,
        help="Explicit dataset_statistics.json path (else the loader's implicit stats).",
    )
    add_model_config_args(parser)
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_argparser().parse_args(argv)
    if not Path(args.ckpt_path).exists():
        print(f"SMOKE FAIL: checkpoint not found: {args.ckpt_path}", file=sys.stderr)
        return 1
    try:
        return run_smoke(args)
    except Exception:
        traceback.print_exc()
        print("SMOKE FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
