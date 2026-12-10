"""Load a checkpoint and run two synchronous inferences.

Each call uses the current image, 38-dim state, and prompt. There is no delay
and no prefix. Execute a returned chunk from step 0 through the end before
requesting the next one. Replace ``demo_observation`` with a real camera
frame and robot state.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.server.sync_infer import load_policy, ready_for_next


def demo_observation():
    state = np.zeros(38, dtype=np.float32)
    state[3] = 1.0
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    return image, state


def run(ckpt: str, prompt: str, device: str, base_vlm: str | None = None) -> int:
    policy = load_policy(ckpt, device=device, base_vlm=base_vlm)
    image, state = demo_observation()
    first = policy.infer(image=image, state=state, prompt=prompt)
    if not first["ready"]:
        print("First inference was not ready")
        return 2
    if not ready_for_next(len(first["actions"]), first["actions"]):
        print("First chunk was not consumed")
        return 2
    second = policy.infer(image=image, state=state, prompt=prompt)
    if not second["ready"]:
        print("Second inference was not ready")
        return 2
    print(
        f"horizon={policy.horizon} action_hz={policy.action_hz} "
        f"action_count={policy.action_count}\n"
        f"first={tuple(first['actions'].shape)} latency_ms={first['latency_ms']:.2f} "
        f"reason={first['reason']} execute_from={first['execute_from']} "
        f"second={tuple(second['actions'].shape)} latency_ms={second['latency_ms']:.2f} "
        f"reason={second['reason']} execute_from={second['execute_from']}"
    )
    print("Execute each chunk from step 0 through the end before requesting the next one.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Load a checkpoint and run two synchronous inferences")
    parser.add_argument("--ckpt", required=True, help="Path to a checkpoint")
    parser.add_argument("--prompt", default="pick up the cup")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--base_vlm",
        default=None,
        help="Qwen3-VL weight directory or model id; defaults to the run config value",
    )
    args = parser.parse_args()
    return run(args.ckpt, args.prompt, args.device, args.base_vlm)


if __name__ == "__main__":
    raise SystemExit(main())
