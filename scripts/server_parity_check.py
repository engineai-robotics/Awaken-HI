#!/usr/bin/env python3
"""Numerical acceptance check for the inference server.

Runs one deterministic inference (fixed payload, fixed torch seed) through
:class:`posttrain.server.service.PolicyService` and writes the resulting arrays
to an ``.npz``. With ``--reference`` it instead compares against a previously
written ``.npz`` and fails on any divergence, which checks that a code change
leaves server outputs unchanged.

Write a reference, then compare::

    python scripts/server_parity_check.py --ckpt_path /abs/run/checkpoints/steps_30000_pytorch_model.pt \\
        --use_bf16 --output /tmp/reference.npz

    python scripts/server_parity_check.py --ckpt_path /abs/run/checkpoints/steps_30000_pytorch_model.pt \\
        --use_bf16 --reference /tmp/reference.npz

Exit codes: 0 pass, 1 setup error, 2 numerical divergence.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from posttrain.server.humanoid_policy import (  # noqa: E402
    IMAGE_KEY,
    PROMPT_KEY,
    SIM_STATE_DIM,
    STATE_KEY,
)
from posttrain.server.service import PolicyService  # noqa: E402
from posttrain.server.websocket_server import add_model_config_args, build_model_loader  # noqa: E402

# Arrays compared between two server implementations, from the sim->model
# bridge through the model output to the decoded executable chunk.
COMPARED = ("state_raw", "state_model", "normalized_actions", "model_actions", "actions")


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_payload(lang: str) -> dict:
    """A fixed, non-degenerate payload: mild joint angles and a textured image."""
    state = np.zeros(SIM_STATE_DIM, dtype=np.float32)
    state[0:3] = np.array([0.12, -0.05, 1.01], dtype=np.float32)
    state[3] = 1.0  # unit wxyz quaternion
    state[7:36] = np.linspace(-0.2, 0.2, 29, dtype=np.float32)
    state[36:38] = np.array([0.1, 0.2], dtype=np.float32)
    image = np.random.RandomState(0).randint(0, 256, size=(224, 224, 3), dtype=np.uint8)
    return {IMAGE_KEY: image, STATE_KEY: state, PROMPT_KEY: lang, "request_id": "parity-check"}


def run_inference(args) -> dict:
    service = PolicyService(
        checkpoint_path=args.ckpt_path,
        device=args.device,
        use_bf16=args.use_bf16,
        quat_order=args.quat_order,
        right_shoulder_pitch_coords=args.right_shoulder_pitch_coords,
        unnorm_key=args.unnorm_key,
        stats_path=args.stats_path,
        model_loader=build_model_loader(args),
    )
    policy = service.policy
    payload = build_payload(args.lang)

    pos, quat, dof, grip = policy._split_sim_state(payload[STATE_KEY])
    state_raw = policy._sim_to_model_raw_state(pos, quat, dof, grip)
    state_model = policy._prepare_model_state(state_raw)

    seed_all(args.seed)
    response = service.handle(
        {"__rpc__": "infer", "request_id": "parity-check", "payload": payload}
    )
    if not response.get("ok"):
        raise RuntimeError(f"inference failed: {response.get('error')}")
    data = response["data"]
    if not data.get("ready"):
        raise RuntimeError(f"inference not ready: {data.get('reason')}")

    arrays = {"state_raw": state_raw, "state_model": state_model}
    arrays.update({name: np.asarray(data[name]) for name in COMPARED if name in data})
    metadata = service.get_metadata()
    print("METADATA:", metadata)
    print("NORM_KEY:", data["norm_key"], "| ACTIONS:", arrays["actions"].shape)
    return arrays


def compare(arrays: dict, reference_path: str, atol: float) -> int:
    reference = np.load(reference_path)
    failures = 0
    print(f"\n=== PARITY REPORT (atol={atol}) vs {reference_path} ===")
    for name in COMPARED:
        if name not in reference or name not in arrays:
            side = "reference" if name not in reference else "candidate"
            print(f"[FAIL] {name}: absent from {side}")
            failures += 1
            continue
        got = np.asarray(arrays[name], dtype=np.float64)
        want = np.asarray(reference[name], dtype=np.float64)
        if got.shape != want.shape:
            print(f"[FAIL] {name}: shape {got.shape} != reference {want.shape}")
            failures += 1
            continue
        max_abs = float(np.max(np.abs(got - want))) if got.size else 0.0
        ok = max_abs <= atol
        failures += 0 if ok else 1
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: shape={list(got.shape)} "
            f"max_abs_diff={max_abs:.6g}"
        )
    if failures:
        print(f"\nPARITY FAIL: {failures} array(s) diverged.")
        return 2
    print("\nPARITY PASS: all compared arrays within tolerance.")
    return 0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic inference parity check.")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lang", default="", help="prompt string; empty covers a null prompt")
    parser.add_argument("--quat_order", default="wxyz", choices=["wxyz", "xyzw"])
    parser.add_argument(
        "--right_shoulder_pitch_coords", default="model", choices=["model", "sim"]
    )
    parser.add_argument("--unnorm_key", default=None)
    parser.add_argument("--stats_path", default=None)
    parser.add_argument("--output", default=None, help="Write the arrays to this .npz.")
    parser.add_argument("--reference", default=None, help="Compare against this .npz.")
    parser.add_argument("--atol", type=float, default=0.0, help="Absolute tolerance (default exact).")
    add_model_config_args(parser)
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_argparser().parse_args(argv)
    if not Path(args.ckpt_path).exists():
        print(f"checkpoint not found: {args.ckpt_path}", file=sys.stderr)
        return 1

    arrays = run_inference(args)
    if args.output:
        np.savez(args.output, **arrays)
        print(f"Wrote {args.output}")
    if args.reference:
        return compare(arrays, args.reference, args.atol)
    if not args.output:
        print("Nothing to do: pass --output to record a reference or --reference to compare.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
