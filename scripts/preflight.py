#!/usr/bin/env python
"""Check backbone, checkpoint, dataset layout and stats before launching training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from posttrain.data.dataset import LE_ROBOT_STATS_FILENAME  # noqa: E402
from posttrain.data.stats_contract import (  # noqa: E402
    ALLOWED_LOCAL_ROOT_STATS_METHODS,
    validate_local_root_provenance,
)

ROBOT_TYPE = "humanoid_local_root"
STATS_PROFILE = "local_root"
PROVENANCE_KEY = "__local_root_provenance__"
VIDEO_SUBKEY = "head_left"
SOURCE_DIM = 57
EXPECTED_SEGMENTS = {
    "dof_pos": (0, 29),
    "gripper": (48, 50),
    "gmr_root_pos": (50, 53),
    "gmr_root_rot": (53, 57),
}


def _truthy(value: str) -> bool:
    return value.strip() not in ("0", "", "false", "False")


def is_hf_repo_id(value: str) -> bool:
    """``org/name`` with no path markers; Hugging Face resolves it at load time."""
    parts = value.split("/")
    return (
        len(parts) == 2
        and all(parts)
        and not value.startswith((".", "~"))
        and not Path(value).exists()
    )


def check_backbone(base_vlm: Path | str) -> None:
    if isinstance(base_vlm, str) and is_hf_repo_id(base_vlm):
        print("base_vlm:", base_vlm, "(Hugging Face repo id; downloaded or read from the HF cache at load time)")
        return
    base_vlm = Path(base_vlm)
    print("base_vlm:", base_vlm, "exists:", base_vlm.exists())
    if not (base_vlm / "config.json").is_file():
        raise FileNotFoundError(f"Backbone {base_vlm} is missing config.json")
    weights = list(base_vlm.glob("*.safetensors")) + list(base_vlm.glob("*.bin"))
    if not weights:
        raise FileNotFoundError(f"Backbone {base_vlm} has no weight files")


def resolve_components(union: Path) -> list[Path]:
    print("dataset dir:", union, "exists:", union.exists())
    manifest_path = union / "union_manifest.json"
    if not manifest_path.is_file():
        assert (union / "meta/info.json").is_file(), f"{union} is not a LeRobot root nor a union"
        return [union]
    manifest = json.loads(manifest_path.read_text())
    assert manifest.get("format") == "virtual_lerobot_union_v1", manifest.get("format")
    components = manifest["components"]
    print("union components:", len(components))
    return [
        Path(str(raw)) if Path(str(raw)).is_absolute() else union / str(raw)
        for raw in components
    ]


def check_component(comp: Path) -> None:
    comp = comp.resolve()
    modality = comp / "meta/modality.json"
    stats = comp / LE_ROBOT_STATS_FILENAME
    print(f"\ncomponent: {comp}")
    for path in (comp / "meta/info.json", modality):
        assert path.is_file(), f"Missing {path}"
    meta = json.loads(modality.read_text())
    for group in ("state", "action"):
        segs = {key: (value["start"], value["end"]) for key, value in meta[group].items()}
        for key, rng in EXPECTED_SEGMENTS.items():
            assert segs.get(key) == rng, f"{comp.name} {group}.{key} {segs.get(key)} != {rng}"
    assert meta["action"]["gmr_root_rot"].get("quaternion_order") == "wxyz", "expected wxyz root rot"
    video_meta = meta.get("video", {})
    assert VIDEO_SUBKEY in video_meta, (
        f"{comp.name} modality.json has no video.{VIDEO_SUBKEY}; available: {sorted(video_meta)}"
    )
    orig = video_meta[VIDEO_SUBKEY].get("original_key") or f"observation.images.{VIDEO_SUBKEY}"
    info_meta = json.loads((comp / "meta/info.json").read_text())
    assert orig in info_meta.get("features", {}), f"{comp.name} info.json features missing {orig}"
    print(f"  camera OK: video.{VIDEO_SUBKEY} -> {orig}")
    if stats.is_file():
        component_stats = json.loads(stats.read_text())
        absolute = component_stats.get("abs", component_stats)
        action_len = len(absolute["action"]["q99"])
        assert action_len == SOURCE_DIM, (comp.name, action_len)
        print(f"  OK: {SOURCE_DIM}-dim source layout + component stats.")
    else:
        print(f"  OK: {SOURCE_DIM}-dim source layout (component stats absent; using unified stats).")


def check_unified_stats(union: Path, comp_dirs: list[Path], chunk: int, require_exact: bool) -> None:
    unified_stats = union / LE_ROBOT_STATS_FILENAME
    assert unified_stats.is_file(), f"Missing unified stats file: {unified_stats}"
    unified = json.loads(unified_stats.read_text())
    assert STATS_PROFILE in unified, f"{unified_stats} is missing {STATS_PROFILE}"
    absolute = unified.get("abs", unified)
    assert len(absolute["action"]["q99"]) == SOURCE_DIM, len(absolute["action"]["q99"])
    print(f"\nunified stats OK: {unified_stats} contains {STATS_PROFILE}")
    print("allowed provenance methods:", sorted(ALLOWED_LOCAL_ROOT_STATS_METHODS))

    provenance = unified.get(PROVENANCE_KEY)
    if provenance is not None:
        print(
            "stats provenance:",
            {key: provenance.get(key) for key in (
                "method", "state_ref", "chunk_size", "num_files_ok", "num_dp_rows",
            )},
        )
    warnings = validate_local_root_provenance(
        provenance,
        chunk_size=chunk,
        component_names=[comp.name for comp in comp_dirs],
        require_exact=require_exact,
    )
    for message in warnings:
        print("WARNING:", message)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--action-chunk-size", type=int, default=50)
    parser.add_argument("--base-vlm", required=True)
    parser.add_argument("--require-exact-stats", default="1")
    parser.add_argument("--robot-type", default=ROBOT_TYPE)
    args = parser.parse_args(argv)

    robot_type = args.robot_type.strip()
    print(f"robot_type={robot_type} -> visual input column: observation.images.{VIDEO_SUBKEY}")
    assert robot_type == ROBOT_TYPE, robot_type
    chunk = args.action_chunk_size
    assert chunk == 50, f"ACTION_CHUNK_SIZE={chunk} must match action_horizon 50"

    check_backbone(args.base_vlm.strip())
    ckpt = Path(args.checkpoint.strip())
    print("checkpoint:", ckpt, "exists:", ckpt.exists())
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint at {ckpt}")

    union = Path(args.dataset_path)
    comp_dirs = resolve_components(union)
    for comp in comp_dirs:
        check_component(comp)
    check_unified_stats(union, comp_dirs, chunk, _truthy(args.require_exact_stats))
    print("\nPreflight OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
