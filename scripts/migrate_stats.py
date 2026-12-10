#!/usr/bin/env python
"""Rename the root-frame profile and provenance keys of a statistics file.

Training reads ``meta/stats_local_root.json`` and looks up the ``local_root``
profile and the ``__local_root_provenance__`` marker. Statistics produced
under other key names are converted by renaming those two keys; every value and
every other key is copied unchanged.

Single file::

    python scripts/migrate_stats.py --input old.json --output meta/stats_local_root.json \\
        --profile-key OLD_PROFILE --provenance-key __OLD_PROFILE_provenance__

A dataset root (a virtual union and all of its components, or one LeRobot root)::

    python scripts/migrate_stats.py --dataset /path/to/union --input-name meta/old.json \\
        --profile-key OLD_PROFILE --provenance-key __OLD_PROFILE_provenance__
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from posttrain.data.dataset import LE_ROBOT_STATS_FILENAME  # noqa: E402

PROFILE_KEY = "local_root"
PROVENANCE_KEY = "__local_root_provenance__"


def migrate(stats: dict, profile_key: str, provenance_key: str | None) -> dict:
    renames = {profile_key: PROFILE_KEY}
    if provenance_key:
        renames[provenance_key] = PROVENANCE_KEY
    if profile_key not in stats:
        raise KeyError(f"profile key {profile_key!r} not found; available: {sorted(stats)}")
    for new in renames.values():
        if new in stats and new not in renames:
            raise KeyError(f"{new!r} already present")
    return {renames.get(key, key): value for key, value in stats.items()}


def migrate_file(source: Path, target: Path, profile_key: str, provenance_key: str | None, force: bool) -> None:
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists; pass --force to overwrite")
    if source.resolve() == target.resolve():
        raise ValueError("input and output must differ")
    stats = json.loads(source.read_text())
    out = migrate(stats, profile_key, provenance_key)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2))
    print(f"{source} -> {target}")


def dataset_roots(root: Path) -> list[Path]:
    manifest = root / "union_manifest.json"
    if not manifest.is_file():
        return [root]
    components = json.loads(manifest.read_text())["components"]
    return [root] + [Path(c) if Path(c).is_absolute() else root / c for c in components]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Statistics file to convert.")
    source.add_argument("--dataset", type=Path, help="Dataset or virtual-union root to convert.")
    parser.add_argument("--output", type=Path, help="Output path for --input.")
    parser.add_argument("--input-name", default=None, help="Statistics file relative to each root for --dataset.")
    parser.add_argument("--profile-key", required=True, help="Existing name of the root-frame statistics profile.")
    parser.add_argument("--provenance-key", default=None, help="Existing name of the provenance marker.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.input is not None:
        if args.output is None:
            parser.error("--output is required with --input")
        migrate_file(args.input, args.output, args.profile_key, args.provenance_key, args.force)
        return 0
    if not args.input_name:
        parser.error("--input-name is required with --dataset")
    for root in dataset_roots(args.dataset):
        src = root / args.input_name
        if not src.is_file():
            print(f"skip {root}: no {args.input_name}")
            continue
        migrate_file(src, root / LE_ROBOT_STATS_FILENAME, args.profile_key, args.provenance_key, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
