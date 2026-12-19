# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modifications Copyright (c) 2026 EngineAI.
#
# Modified by [Fangjing Wang/ SUST University] in [2025]. 
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025]. 
# Modification: [suport topdowm processing, suport param from config].
# Further substantially modified and refactored by EngineAI.
# StarVLA-derived portions retain their MIT license and attribution; EngineAI
# modifications are licensed under Apache-2.0. See THIRD_PARTY_NOTICES.md.

import json
from pathlib import Path
from typing import Sequence
from omegaconf import OmegaConf

from posttrain.data.dataset import (
    LE_ROBOT_STATS_FILENAME,
    LeRobotSingleDataset,
    LeRobotMixtureDataset,
)
from posttrain.data.embodiment import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag
from posttrain.data.robot import ROBOT_TYPE_CONFIG_MAP

def collate_fn(batch):
    return batch

def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    # Optional per-run action chunk length override (only for configs that opt in
    # via an ``action_chunk_size`` attribute, e.g. humanoid_local_root).
    if data_cfg is not None:
        chunk_size = data_cfg.get("action_chunk_size", None)
        if chunk_size is not None and hasattr(data_config, "action_chunk_size"):
            data_config.action_chunk_size = int(chunk_size)
    modality_config = data_config.modality_config()
    no_clip = data_cfg.get("joint_no_clip", False) if data_cfg is not None else False
    transforms = data_config.transform(joint_no_clip=no_clip)
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]
    
    video_backend = data_cfg.get("video_backend", "pyav") if data_cfg else "torchvision_av"
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend,
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )


def resolve_virtual_union_components(dataset_path: Path | str) -> list[Path]:
    """Resolve a zero-copy ``virtual_lerobot_union_v1`` manifest.

    A virtual union deliberately has no monolithic ``meta/episodes.jsonl`` or
    rewritten Parquets.  Each component remains a normal LeRobot root and the
    mixture loader delegates samples to it, preserving episode/task indices.
    """

    root = Path(dataset_path).expanduser().resolve()
    manifest_path = root / "union_manifest.json"
    if not manifest_path.is_file():
        if (root / "meta" / "info.json").is_file():
            return [root]
        raise FileNotFoundError(
            f"{root} is neither a LeRobot dataset nor a virtual union "
            "(missing meta/info.json and union_manifest.json)"
        )
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") != "virtual_lerobot_union_v1":
        raise ValueError(
            f"unsupported virtual union format: {manifest.get('format')!r}"
        )
    raw_components = manifest.get("components")
    if not isinstance(raw_components, list) or len(raw_components) < 2:
        raise ValueError(f"{manifest_path}: components must contain at least two paths")
    components: list[Path] = []
    seen: set[Path] = set()
    for raw_component in raw_components:
        component = Path(str(raw_component))
        if not component.is_absolute():
            component = root / component
        component = component.resolve()
        if component in seen:
            raise ValueError(f"duplicate virtual union component: {component}")
        if not (component / "meta" / "info.json").is_file():
            raise FileNotFoundError(
                f"virtual union component is not a LeRobot root: {component}"
            )
        seen.add(component)
        components.append(component)
    return components


def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)

    # Virtual-union path: when ``dataset_path`` points at a
    # ``virtual_lerobot_union_v1`` manifest (or a plain LeRobot root), expand it
    # into a delegated component mixture. By default each component keeps its own
    # metadata and stats. Set ``datasets.vla_data.use_unified_stats=true`` to make
    # every component read the union root stats instead, so the virtual union
    # behaves like one complete dataset for normalization.
    dataset_path = data_cfg.get("dataset_path")
    if dataset_path:
        robot_type = str(data_cfg.get("robot_type", "humanoid_local_root"))
        union_root = Path(str(dataset_path)).expanduser().resolve()
        if data_cfg.get("use_unified_stats", False) not in ["False", False]:
            data_cfg.unified_stats_path = str(union_root / LE_ROBOT_STATS_FILENAME)
        component_paths = resolve_virtual_union_components(dataset_path)
        dataset_mixture = [
            (
                make_LeRobotSingleDataset(
                    component.parent,
                    component.name,
                    robot_type,
                    delete_pause_frame=delete_pause_frame,
                    data_cfg=data_cfg,
                ),
                1.0,
            )
            for component in component_paths
        ]
        # A union represents concatenation by default: equal nominal component
        # weights are multiplied by component transition counts.  Callers can
        # explicitly override this to request equal-dataset sampling.
        return LeRobotMixtureDataset(
            dataset_mixture,
            mode=mode,
            balance_dataset_weights=bool(
                data_cfg.get("balance_dataset_weights", True)
            ),
            balance_trajectory_weights=bool(
                data_cfg.get("balance_trajectory_weights", True)
            ),
            seed=seed,
            data_cfg=data_cfg,
            **kwargs,
        )

    raise ValueError(
        "dataset_path is required. This loader reads one LeRobot root or a "
        "virtual union manifest and does not use a named mixture table."
    )
