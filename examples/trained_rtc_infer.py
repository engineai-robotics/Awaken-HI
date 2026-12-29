# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0

"""Run two trained-RTC inferences with one command.

From the repository root::

    python examples/trained_rtc_infer.py --ckpt /path/to/checkpoint.pt

The first call uses ``delay=0`` and no prefix. The second call turns the first
call's latency into control steps. When that count is within ``max_prefix_steps``,
slice a prefix and run again, then execute from ``execute_from``. When it exceeds
the cap, ``infer`` restarts from an empty prefix, ``execute_from`` is 0, and the
call does not raise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.server.trained_rtc import load_policy


def demo_observation():
    """A 38-D state with an identity quaternion and a blank image.

    This only checks that a checkpoint can complete two calls.
    """
    state = np.zeros(38, dtype=np.float32)
    state[3] = 1.0
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    return image, state


def run(ckpt: str, prompt: str, device: str, base_vlm=None, attn_implementation=None) -> int:
    policy = load_policy(ckpt, device=device, base_vlm=base_vlm, attn_implementation=attn_implementation)
    image, state = demo_observation()
    first = policy.infer(image=image, state=state, prompt=prompt, delay=0, prefix=None)
    if not first["ready"]:
        print(f"First inference was not ready: {first['reason']}")
        return 2
    delay = policy.delay_steps(float(first["latency_ms"]) / 1000.0)
    prefix = None
    if delay <= policy.max_prefix_steps:
        prefix = policy.make_prefix(first["actions"], 0, delay)
    second = policy.infer(image=image, state=state, prompt=prompt, delay=delay, prefix=prefix)
    if not second["ready"]:
        print(f"Second inference was not ready: {second['reason']}")
        return 2
    start = int(second["execute_from"])
    if second["reason"] != "delay_exceeds_trained_max":
        kept = second["actions"][:delay]
        if not np.array_equal(kept, prefix):
            print("Returned prefix does not match the supplied prefix")
            return 3
    print(
        f"horizon={policy.action_horizon} max_prefix_steps={policy.max_prefix_steps} "
        f"action_hz={policy.action_hz}"
    )
    print(
        f"first={first['actions'].shape} latency_ms={first['latency_ms']} "
        f"delay={delay} second={second['actions'].shape} reason={second['reason']} "
        f"execute_from={start}"
    )
    if start == 0 and delay > policy.max_prefix_steps:
        print("Delay exceeds the trained cap. Execute this chunk from step 0 and do not reuse the previous prefix.")
    else:
        print("Execute the second chunk from execute_from. Earlier steps keep the previous prefix.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a trained RTC checkpoint and run two inferences")
    parser.add_argument("--ckpt", required=True, help="Path to a trained RTC checkpoint")
    parser.add_argument("--prompt", default="pick up the cup")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base_vlm", help="Override the Qwen3-VL weight directory or model id")
    parser.add_argument("--attn_implementation", help="Override the attention backend (for example sdpa)")
    args = parser.parse_args()
    raise SystemExit(run(**vars(args)))


if __name__ == "__main__":
    main()
