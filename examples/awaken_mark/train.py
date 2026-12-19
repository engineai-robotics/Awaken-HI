# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0

"""Validate the native 30 Hz recipe and run the shared training launcher."""

import argparse
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

from .dataset import read_training_set, validate_stats


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--check", action="store_true", help="Validate the data and overrides without training")
    cli.add_argument(
        "--datasets.vla_data.joint_no_clip", type=str.lower, choices=("true", "false"), default="true"
    )
    cli.add_argument("--framework.qwenvl.attn_implementation", choices=("flash_attention_2", "sdpa"))
    cli.add_argument("--trainer.num_warmup_steps", type=int)
    cli.add_argument("--trainer.save_interval", type=_positive)
    cli.add_argument("--trainer.logging_frequency", type=_positive)
    options = vars(cli.parse_args())
    check = options.pop("check")
    if (options["trainer.num_warmup_steps"] or 0) < 0:
        cli.error("num_warmup_steps cannot be negative")
    if not os.getenv("DATASET_PATH"):
        cli.error("Set DATASET_PATH to a native LeRobot v2 root")
    env = os.environ.copy()
    env["RUN_ID"] = env.get("RUN_ID") or "Awaken-Mark"
    env.setdefault("PER_DEVICE_BATCH_SIZE", "4")
    env.setdefault("MAX_TRAIN_STEPS", "40000")
    env.update(ACTION_CHUNK_SIZE="50", PREWARM_SPLITS="train", EXCLUDE_BAD_EPISODES="true")
    output = Path(env.get("RUN_ROOT_DIR") or "./playground/Checkpoints")
    try:
        _positive(env["MAX_TRAIN_STEPS"])
        root = Path(env["DATASET_PATH"]).expanduser().resolve()
        with tempfile.TemporaryDirectory() if check else nullcontext(output / ".awaken_mark") as cache:
            data = read_training_set(root, cache=Path(cache))
            validate_stats(data)
    except (OSError, ValueError, KeyError, TypeError, argparse.ArgumentTypeError) as exc:
        cli.error(str(exc))
    print(
        f"Awaken-Mark training split: {len(data.lengths)} episodes, {sum(data.lengths.values())} frames",
        flush=True,
    )
    if check:
        return

    # A launcher may already have opened train.log in an otherwise fresh directory.
    run = output / env["RUN_ID"]
    artifacts = ("checkpoints", "final_model", "config.yaml", "dataset_statistics.json", "summary.jsonl")
    if any((run / name).exists() for name in artifacts):
        cli.error(f"Training output already exists in {run}. Choose a fresh RUN_ID.")
    env["DATASET_PATH"] = str(data.root)
    options["trainer.eval_interval"] = 0
    options["trainer.eval_enable_train_set"] = "false"
    options["trainer.eval_enable_test_set"] = "false"
    options["datasets.vla_data.episode_split_policy"] = "null"
    if env.get("CONFIG_YAML"):
        options["datasets.vla_data.episode_split"] = "train"
    args = [f"--{key}={value}" for key, value in options.items() if value is not None]
    os.execvpe("bash", ["bash", "scripts/train.sh", *args], env)


if __name__ == "__main__":
    main()
