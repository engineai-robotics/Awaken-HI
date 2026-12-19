# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0

"""Inspect a 30 Hz LeRobot v2 release and compute optional training statistics."""

import argparse
import errno
import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from posttrain.model.checkpoint_bundle import sha256_file

HORIZON = 50
STATS_FILE = "meta/stats_local_root.json"


@dataclass(frozen=True)
class TrainingSet:
    """Map retained episode IDs to frame counts without renumbering the release."""

    root: Path
    info: dict[str, Any]
    lengths: dict[int, int]

    def selection_hash(self) -> str:
        """Identify the exact episodes and frame counts used for statistics."""
        return hashlib.sha256(json.dumps(sorted(self.lengths.items())).encode()).hexdigest()

    def parquet_path(self, episode: int) -> Path:
        """Locate a demonstration using its original LeRobot episode ID."""
        return self.root / self.info["data_path"].format(
            episode_chunk=episode // self.info["chunks_size"], episode_index=episode
        )

    def train_parquet_sha256(self) -> str:
        """Bind statistics to training file contents, independently of the root path."""
        digest = hashlib.sha256()
        for episode in sorted(self.lengths):
            checksum = sha256_file(self.parquet_path(episode))
            digest.update(f"{episode}:{checksum}\n".encode())
        return digest.hexdigest()


def _episodes(root: Path) -> TrainingSet:
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    if info["fps"] != 30 or info.get("action_horizon", HORIZON) != HORIZON:
        raise ValueError("Awaken-Mark training requires 30 Hz data and a 50-step action horizon")
    rows = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    lengths = {e["episode_index"]: e["length"] for e in rows}
    if any(type(i) is not int or i < 0 or type(n) is not int or n < 1 for i, n in lengths.items()):
        raise ValueError("Expected non-negative episode IDs and positive episode lengths")
    if len(lengths) != len(rows) or len(rows) != info["total_episodes"]:
        raise ValueError("Duplicate or missing episodes in meta/episodes.jsonl")
    return TrainingSet(root, info, lengths)


def _exclusion_file(meta: Path) -> Path | None:
    paths = [meta / "exclude_episodes.json", meta / "video_scan/exclude_episodes.json"]
    if config := os.getenv("CONFIG_YAML"):
        custom = OmegaConf.select(OmegaConf.load(config), "datasets.vla_data.exclude_episodes_path")
        if custom:
            paths.insert(0, Path(str(custom)))
    return next((path for path in paths if path.is_file()), None)


def _train_metadata(data: TrainingSet, selected: set[int]) -> dict[str, bytes]:
    """Project the release metadata onto the training IDs without renumbering them."""
    meta = data.root / "meta"
    ids = [i for i in data.lengths if i in selected]
    videos = sum(feature["dtype"] == "video" for feature in data.info["features"].values())
    info = dict(
        data.info,
        total_episodes=len(ids),
        total_frames=sum(data.lengths[i] for i in ids),
        total_videos=len(ids) * videos,
        splits={"train": f"0:{len(ids)}"},
    )

    def encode(obj: dict) -> bytes:
        return (json.dumps(obj, indent=2) + "\n").encode()

    files = {"info.json": encode(info), "splits.json": encode({"train": ids})}
    for name in ("tasks.jsonl", "modality.json", "stats.json", "state_action_semantics.json"):
        if (meta / name).is_file():
            files[name] = (meta / name).read_bytes()
    files["stats_local_root.json"] = (data.root / STATS_FILE).read_bytes()
    if path := _exclusion_file(meta):
        files["exclude_episodes.json"] = path.read_bytes()
    for name in ("episodes.jsonl", "episodes_stats.jsonl", "source_map.jsonl"):
        if (meta / name).is_file():
            lines = (meta / name).read_bytes().splitlines(keepends=True)
            files[name] = b"".join(line for line in lines if json.loads(line)["episode_index"] in selected)

    if "source_map.jsonl" in files:
        sources = {
            row["episode_index"]: row for row in map(json.loads, files["source_map.jsonl"].splitlines())
        }
        if sources.keys() != selected or any(
            row.get("split", "train") != "train" for row in sources.values()
        ):
            raise ValueError("Training IDs conflict with meta/source_map.jsonl")
        if (meta / "benchmark_tasks.json").is_file():
            tasks = json.loads((meta / "benchmark_tasks.json").read_bytes())
            for task in tasks["tasks"]:
                if not selected.issuperset(task["train"]) or selected.intersection(task["test"]):
                    raise ValueError("Training IDs conflict with meta/benchmark_tasks.json")
                rows = [sources[i] for i in task["train"]]
                counts = Counter("sim" + row["source_sim_version"].replace(".", "") for row in rows)
                task.update(episodes=len(rows), frames=sum(row["frames"] for row in rows), test=[])
                for key in task:
                    if key.startswith("sim") and key[3:].isdigit():
                        task[key] = counts[key]
            files["benchmark_tasks.json"] = encode(tasks)
    return files


def _episode_files(info: dict, selected: set[int]) -> Iterator[Path]:
    videos = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    if type(info["chunks_size"]) is not int or info["chunks_size"] < 1:
        raise ValueError("Expected a positive chunks_size")
    for i in selected:
        args = dict(episode_chunk=i // info["chunks_size"], episode_index=i)
        paths = [info["data_path"].format(**args)]
        paths.extend(info["video_path"].format(video_key=key, **args) for key in videos)
        for rel in map(Path, paths):
            if not rel.parts or rel.parts[0] not in ("data", "videos") or ".." in rel.parts:
                raise ValueError(f"Invalid episode path: {rel}")
            yield rel


def _training_view(data: TrainingSet, selected: set[int], cache: Path) -> Path:
    """Publish a complete train-only root atomically, including for concurrent launches."""
    files = _train_metadata(data, selected)
    digest = hashlib.sha256(str(data.root).encode())
    for name, content in sorted(files.items()):
        digest.update(name.encode())
        digest.update(hashlib.sha256(content).digest())
    parent = cache.resolve() / digest.hexdigest()
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / "train"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "train"
            (stage / "meta").mkdir(parents=True)
            for name, content in files.items():
                (stage / "meta" / name).write_bytes(content)
            for rel in _episode_files(data.info, selected):
                src = data.root / rel
                if not src.is_file():
                    raise FileNotFoundError(src)
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                (stage / rel).symlink_to(src)
            try:
                return stage.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise

    # Only reuse the published view if it still matches the requested split.
    if (target / "union_manifest.json").exists() or (
        "exclude_episodes.json" not in files and _exclusion_file(target / "meta") is not None
    ):
        raise ValueError(f"Unexpected dataset overrides in {target}")
    for name, content in files.items():
        if (target / "meta" / name).read_bytes() != content:
            raise ValueError(f"Modified training metadata in {target}: {name}")
    for rel in _episode_files(data.info, selected):
        if not (target / rel).samefile(data.root / rel):
            raise ValueError(f"Unexpected training link: {target / rel}")
    return target


def read_training_set(root: Path, *, cache: Path | None = None) -> TrainingSet:
    """Read a training root or, when given a cache, isolate a release's official train split."""
    meta = root / "meta"
    data = _episodes(root)
    info, lengths = data.info, data.lengths
    manifest = meta / "splits.json"
    if manifest.exists():
        splits = json.loads(manifest.read_text())
        if cache is not None and isinstance(splits, dict) and set(splits) == {"train", "test"}:
            train, test = splits["train"], splits["test"]
            if (
                not all(isinstance(group, list) and group for group in (train, test))
                or any(type(i) is not int for i in train + test)
                or sorted(train + test) != sorted(lengths)
            ):
                raise ValueError("Expected disjoint train/test IDs covering every episode exactly once")
            ranges = {"train": f"0:{len(train)}", "test": f"{len(train)}:{len(lengths)}"}
            if info.get("splits") and (
                info["splits"] != ranges
                or sorted(train) != list(range(len(train)))
                or sorted(test) != list(range(len(train), len(lengths)))
            ):
                raise ValueError("meta/splits.json conflicts with meta/info.json")
            stats = json.loads((root / STATS_FILE).read_bytes())
            provenance = stats.get("__local_root_provenance__", {})
            scope = provenance.get("scope")
            if info.get("statistics_split", "train") != "train" or scope not in (
                None,
                "train",
                "filtered_train_only",
            ):
                raise ValueError("Expected normalization statistics computed on the training split")
            view = read_training_set(_training_view(data, set(train), cache))
            counts = {"num_files_ok": len(view.lengths), "num_dp_rows": sum(view.lengths.values())}
            if any(provenance.get(key, count) != count for key, count in counts.items()):
                raise ValueError("Normalization statistics do not match the retained training episodes")
            return view
        train_ids = splits.get("train") if isinstance(splits, dict) else None
        if (
            not isinstance(train_ids, list)
            or set(splits) != {"train"}
            or any(type(i) is not int for i in train_ids)
            or sorted(train_ids) != sorted(lengths)
        ):
            raise ValueError("Expected a train-only meta/splits.json matching all IDs in meta/episodes.jsonl")
    if info.get("splits") and info["splits"] != {"train": f"0:{len(lengths)}"}:
        raise ValueError("Use a train-only LeRobot root. Separate held-out episodes before training.")
    if path := _exclusion_file(meta):
        payload = json.loads(path.read_text())
        ids = payload.get("episode_indices") if isinstance(payload, dict) else payload
        if not isinstance(ids, list) or any(not str(i).isdecimal() for i in ids):
            raise ValueError(f"{path}: expected a list of non-negative episode IDs")
        for episode in ids:
            lengths.pop(int(episode), None)
    if not lengths:
        raise ValueError("No training episodes remain")
    return TrainingSet(root, info, lengths)


def validate_stats(data: TrainingSet) -> None:
    """Reject stale selection hashes. Older release files may omit the hash."""
    path = data.root / STATS_FILE
    if not path.is_file():
        raise ValueError(
            f"Missing {path}. Run python -m examples.awaken_mark.dataset DATASET_PATH --compute-stats"
        )
    stats = json.loads(path.read_text())
    if "local_root" not in stats:
        raise ValueError(f"{path} has no local_root statistics")
    provenance = stats.get("__local_root_provenance__", {})
    expected = provenance.get("train_selection_sha256")
    if provenance.get("fps", 30) != 30 or provenance.get("chunk_size", HORIZON) != HORIZON:
        raise ValueError(f"{path} was generated at a different frame rate or action horizon")
    if expected is not None and expected != data.selection_hash():
        raise ValueError(f"{path} was generated from a different training selection")
    if (
        "train_parquet_sha256" in provenance
        and provenance["train_parquet_sha256"] != data.train_parquet_sha256()
    ):
        raise ValueError(f"{path} was generated from different training Parquet files")


def main() -> None:
    """Validate the release or write a missing statistics file without replacing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compute-stats", action="store_true", help="Create missing training statistics")
    args = parser.parse_args()
    data = read_training_set(args.root)
    if args.compute_stats:
        from .stats import compute_stats

        path = data.root / STATS_FILE
        if path.exists():
            parser.error(f"{path} already exists")
        text = json.dumps(compute_stats(data), allow_nan=False, indent=2)
        with path.open("x") as stream:
            stream.write(text + "\n")
        print(f"Wrote {path}")
    validate_stats(data)
    print(f"Train: {len(data.lengths)} episodes, {sum(data.lengths.values())} frames.")


if __name__ == "__main__":
    main()
