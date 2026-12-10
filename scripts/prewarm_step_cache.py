#!/usr/bin/env python
"""Pre-warm the virtual-union compact step-index caches before training.

The first time a virtual union is trained on,
the loader has to build a ``meta/steps_data_index_<key>_compact.pkl`` for every
component and for every ``episode_split`` the run uses (the training ``train``
split plus the held-out ``test`` split for eval). Doing that inside
``accelerate launch`` blocks every rank behind rank-0 while the index is built,
and on a multi-node job the non-zero nodes just sit in a barrier.

This standalone helper builds the exact same caches ahead of time, WITHOUT
spinning up a GPU / VLM / DataLoader and WITHOUT decoding any video. It simply
constructs the mixture dataset (which writes each component's compact index as a
side effect of ``LeRobotSingleDataset.__init__``) for each requested split, then
reports, per component/split, whether the cache was reused (hit) or freshly
built (miss), the resolved cache path, and the elapsed time.

Because it reuses ``get_vla_dataset`` with the same knobs the training launcher
passes (``trust_metadata_language``, ``episode_split_policy``,
``val_stride``, ``action_mode=abs`` ...), the ``config_key`` -- and therefore the
cache filename -- matches what training will look up, so the warmed caches are
picked up verbatim.

Usage::

    python scripts/prewarm_step_cache.py \
        --dataset-path /path/to/virtual_union \
        --robot-type humanoid_local_root \
        --splits train --val-stride 1000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

# Allow ``python scripts/prewarm_step_cache.py`` without PYTHONPATH pre-set
# (mirrors how scripts/train.sh exports the repo root).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from posttrain.data.api import (  # noqa: E402
    get_vla_dataset,
    resolve_virtual_union_components,
)
from resolve_split_settings import normalize_episode_split_policy  # noqa: E402

_COMPACT_GLOB = "steps_data_index_*_compact.pkl"


def _snapshot_compact_caches(components: list[Path]) -> set[Path]:
    """Return every existing compact step-index cache across all components."""
    existing: set[Path] = set()
    for component in components:
        meta_dir = component / "meta"
        if meta_dir.is_dir():
            existing.update(meta_dir.glob(_COMPACT_GLOB))
    return existing


def _build_base_cfg(args: argparse.Namespace) -> dict:
    """Mirror the training launcher's ``datasets.vla_data`` knobs for the loader.

    Only the fields that influence the compact-step ``config_key`` (or that the
    loader requires to construct the dataset) matter here; visual / batching
    knobs are irrelevant because we never read a frame.
    """
    return {
        "dataset_py": "lerobot_datasets",
        "dataset_path": args.dataset_path,
        "robot_type": args.robot_type,
        "trust_metadata_language": bool(args.trust_metadata_language),
        "action_mode": args.action_mode,
        "stats_profile": args.stats_profile,
        "use_unified_stats": True,
        "action_chunk_size": args.action_chunk_size,
        "include_state": True,
        "video_backend": "pyav",
        "per_device_batch_size": 1,
        "num_workers": 0,
        "sequential_step_sampling": False,
        # These three drive the compact-step ``config_key`` and MUST match the
        # training config so the warmed cache is reused verbatim.
        "episode_split_policy": normalize_episode_split_policy(args.episode_split_policy),
        "val_stride": args.val_stride,
        "exclude_bad_episodes": bool(args.exclude_bad_episodes),
        # Union concatenation semantics (same defaults as training).
        "balance_dataset_weights": True,
        "balance_trajectory_weights": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-warm virtual-union compact step-index caches."
    )
    parser.add_argument(
        "--dataset-path",
        required=True,
        help="Virtual-union manifest dir (or a plain LeRobot root).",
    )
    parser.add_argument(
        "--robot-type",
        default="humanoid_local_root",
        help="Robot type config; must match the training launcher's ROBOT_TYPE.",
    )
    parser.add_argument(
        "--splits",
        default=None,
        help="Comma-separated episode splits to warm (default: train,test with "
        "a split policy, train when the policy is null).",
    )
    parser.add_argument(
        "--val-stride",
        type=int,
        default=1000,
        help="episode_split_policy=stride hold-out stride (must match training).",
    )
    parser.add_argument(
        "--episode-split-policy",
        default="stride",
        type=normalize_episode_split_policy,
        help="Episode split policy (must match training; default: stride). "
        "Use null to retain every eligible training episode.",
    )
    parser.add_argument(
        "--action-mode",
        default="abs",
        help="Action mode (must match training; default: abs).",
    )
    parser.add_argument(
        "--stats-profile",
        default="local_root",
        help="Stats profile (must match training; default: local_root).",
    )
    parser.add_argument(
        "--action-chunk-size",
        type=int,
        default=50,
        help="Action chunk size (must match training; default: 50).",
    )
    parser.add_argument(
        "--trust-metadata-language",
        default="true",
        help="Trust validated episode language metadata (skip per-episode "
        "Parquet reads). true/false; default true to match the union launcher.",
    )
    parser.add_argument(
        "--exclude-bad-episodes",
        default="true",
        help="Honor meta/exclude_episodes.json if present (must match training).",
    )
    args = parser.parse_args()

    # Normalize the two string-ish booleans (argparse ``store_true`` would break
    # ``--flag false``; we accept explicit true/false to mirror the CLI knobs).
    args.trust_metadata_language = str(args.trust_metadata_language).lower() not in (
        "0",
        "false",
        "no",
        "",
    )
    args.exclude_bad_episodes = str(args.exclude_bad_episodes).lower() not in (
        "0",
        "false",
        "no",
        "",
    )

    requested_splits = args.splits
    if requested_splits is None:
        requested_splits = "train" if args.episode_split_policy is None else "train,test"
    splits = [s.strip() for s in requested_splits.split(",") if s.strip()]
    if not splits:
        print("[prewarm] no splits requested; nothing to do.")
        return 0

    components = resolve_virtual_union_components(args.dataset_path)
    print(
        f"[prewarm] dataset_path={args.dataset_path}\n"
        f"[prewarm] robot_type={args.robot_type} splits={splits} "
        f"val_stride={args.val_stride} policy={args.episode_split_policy} "
        f"trust_metadata_language={args.trust_metadata_language}"
    )
    print(f"[prewarm] union expands to {len(components)} component(s):")
    for component in components:
        print(f"[prewarm]   - {component}")

    # Snapshot which compact caches already exist so we can classify each
    # component/split as a cache hit vs a fresh build afterwards.
    preexisting = _snapshot_compact_caches(components)

    base_cfg = _build_base_cfg(args)
    summary: list[tuple[str, str, str, int, int, str]] = []
    had_error = False

    for split in splits:
        split_cfg = OmegaConf.create({**base_cfg, "episode_split": split})
        mode = "train" if split == "train" else "test"
        print(f"\n[prewarm] === split={split} (mode={mode}) ===")
        start = time.time()
        try:
            dataset = get_vla_dataset(data_cfg=split_cfg, mode=mode)
        except Exception as exc:  # noqa: BLE001
            had_error = True
            print(f"[prewarm] ERROR building split={split}: {exc}")
            continue
        elapsed = time.time() - start
        print(
            f"[prewarm] split={split} built in {elapsed:.1f}s "
            f"(total steps={len(dataset):,})"
        )

        for single in dataset.datasets:
            config_key = single._get_steps_config_key()
            cache_path = (
                single.dataset_path
                / "meta"
                / f"steps_data_index_{config_key}_compact.pkl"
            )
            status = "hit" if cache_path in preexisting else "built"
            summary.append(
                (
                    split,
                    single.dataset_name,
                    status,
                    len(single),
                    len(single.trajectory_ids),
                    str(cache_path),
                )
            )
            print(
                f"[prewarm]   [{status}] {single.dataset_name}: "
                f"steps={len(single):,} episodes={len(single.trajectory_ids):,}\n"
                f"[prewarm]           -> {cache_path}"
            )

    print("\n[prewarm] ===== summary =====")
    n_hit = sum(1 for row in summary if row[2] == "hit")
    n_built = sum(1 for row in summary if row[2] == "built")
    for split, name, status, steps, episodes, path in summary:
        print(
            f"[prewarm]   split={split} component={name} status={status} "
            f"steps={steps:,} episodes={episodes:,}"
        )
    print(
        f"[prewarm] totals: {len(summary)} component-splits "
        f"({n_hit} hit, {n_built} built)"
    )

    if had_error:
        print("[prewarm] FAILED: at least one split could not be built.")
        return 1
    print("[prewarm] OK: all requested compact step caches are warm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
