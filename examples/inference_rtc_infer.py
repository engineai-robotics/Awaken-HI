"""Load an ordinary checkpoint and run two guided RTC inferences.

The first call uses the current image, 38-dim state, and prompt with no prefix.
The second call turns that latency into a delay and passes the first chunk
back as the prefix. Replace ``demo_observation`` with a real camera frame and
robot state. No extra wait is inserted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.server.inference_rtc import delay_steps, load_policy, make_prefix


def demo_observation():
    state = np.zeros(38, dtype=np.float32)
    state[3] = 1.0
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    return image, state


def run(ckpt: str, prompt: str, device: str, base_vlm: str | None = None) -> int:
    policy = load_policy(ckpt, device=device, base_vlm=base_vlm)
    image, state = demo_observation()
    first = policy.infer(image=image, state=state, prompt=prompt, delay=0, prefix=None)
    if not first["ready"]:
        print("First inference was not ready")
        return 2
    delay = delay_steps(
        first["latency_ms"] / 1000.0,
        action_hz=policy.action_hz,
        horizon=policy.horizon,
    )
    try:
        prefix = make_prefix(first["actions"], 0, delay, horizon=policy.horizon)
    except ValueError:
        prefix = first["actions"]
    second = policy.infer(image=image, state=state, prompt=prompt, delay=delay, prefix=prefix)
    if not second["ready"]:
        print("Second inference was not ready")
        return 2
    prefix_shape = None if prefix is None else tuple(prefix.shape)
    print(
        f"horizon={policy.horizon} action_hz={policy.action_hz}\n"
        f"first={tuple(first['actions'].shape)} latency_ms={first['latency_ms']:.2f} "
        f"delay={delay} prefix={prefix_shape} "
        f"second={tuple(second['actions'].shape)} reason={second['reason']} "
        f"execute_from={second['execute_from']}"
    )
    if second["reason"] == "bootstrap":
        print(
            "Delay covers the prefix. This call drops it and regenerates a full chunk from step 0."
        )
    else:
        print(
            "Execute the second chunk from execute_from. "
            "Earlier steps are guided by the previous chunk and may differ from it."
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Load an ordinary checkpoint and run two guided RTC inferences"
    )
    parser.add_argument("--ckpt", required=True, help="Path to an ordinary checkpoint")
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
