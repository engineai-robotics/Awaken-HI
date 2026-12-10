# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0
# Substantially modified and refactored by EngineAI.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""
In this file, we define 3 types of datasets:
1. LeRobotSingleDataset: a single dataset for a given embodiment tag
2. LeRobotMixtureDataset: a mixture of datasets for a given list of embodiment tags
3. CachedLeRobotSingleDataset: a single dataset for a given embodiment tag,
                                with caching for the video frames

See `scripts/load_dataset.py` for examples on how to use these datasets.
"""
import os
import hashlib
import json, torch
import copy
import time
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Sequence
import os, random
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from torch.utils.data import Dataset
from tqdm import tqdm
from PIL import Image
import torch.distributed as dist

from posttrain.data.video_reader import get_all_frames, get_frames_by_timestamps
from posttrain.data.image_resolution import choose_image_size, parse_train_image_sizes
from posttrain.data.sampling import (
    build_sampling_steps,
    normalize_sampling_repeat_rules,
    sampling_metadata_fields,
)

from posttrain.data.embodiment import EmbodimentTag
from posttrain.data.schema import (
    DatasetMetadata,
    DatasetStatisticalValues,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
)
from posttrain.data.transform import ComposedModalityTransform

from functools import partial
from typing import Tuple, List
import pickle
import gc


def _sampling_metadata_value(value):
    """Convert only filter fields from Parquet scalars to JSON scalar semantics."""
    if isinstance(value, np.generic):
        value = value.item()
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return value


# LeRobot v2.0 dataset file names 
LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats_local_root.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
LE_ROBOT_STEPS_FILENAME = "meta/steps.pkl"
EPSILON = 5e-4


def _distributed_rank_info() -> tuple[int, int, int]:
    """Return global rank, local rank, and world size without requiring dist init."""
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, local_rank, world_size


def _rank_log(message: str) -> None:
    rank, local_rank, world_size = _distributed_rank_info()
    host = os.uname().nodename
    print(
        f"[rank={rank}/{world_size} local_rank={local_rank} host={host}] {message}",
        flush=True,
    )


class CompactStepIndex:
    """Memory-efficient step index backed by per-trajectory lengths.

    The previous ``list[(trajectory_id, base_index)]`` representation allocates
    one Python tuple per frame. For large datasets this is tens of millions of
    tuples per process. This index stores only trajectory ids and cumulative
    lengths, and resolves a step with a binary search.
    """

    def __init__(self, trajectory_ids: Sequence[int], trajectory_lengths: Sequence[int]):
        ids = np.asarray(trajectory_ids, dtype=np.int64)
        lengths = np.asarray(trajectory_lengths, dtype=np.int64)
        if ids.shape[0] != lengths.shape[0]:
            raise ValueError(
                f"trajectory_ids and trajectory_lengths must have same length, "
                f"got {ids.shape[0]} and {lengths.shape[0]}"
            )
        keep = lengths > 0
        self.trajectory_ids = ids[keep]
        self.trajectory_lengths = lengths[keep]
        self.cumulative_lengths = np.cumsum(self.trajectory_lengths, dtype=np.int64)

    def __len__(self) -> int:
        if self.cumulative_lengths.size == 0:
            return 0
        return int(self.cumulative_lengths[-1])

    def __getitem__(self, index: int) -> tuple[int, int]:
        index = int(index)
        total = len(self)
        if index < 0:
            index += total
        if index < 0 or index >= total:
            raise IndexError(index)
        traj_pos = int(np.searchsorted(self.cumulative_lengths, index, side="right"))
        traj_start = 0 if traj_pos == 0 else int(self.cumulative_lengths[traj_pos - 1])
        return int(self.trajectory_ids[traj_pos]), int(index - traj_start)

    def to_cache_payload(self) -> dict:
        return {
            "format": "compact_step_index_v1",
            "trajectory_ids": self.trajectory_ids,
            "trajectory_lengths": self.trajectory_lengths,
        }

    @classmethod
    def from_cache_payload(cls, payload: dict) -> "CompactStepIndex":
        return cls(payload["trajectory_ids"], payload["trajectory_lengths"])

#  LeRobot v3.0 dataset file names 
LE_ROBOT3_TASKS_FILENAME = "meta/tasks.parquet"
LE_ROBOT3_EPISODE_FILENAME = "meta/episodes/*/*.parquet"


def _normalize_action_mode(mode: str) -> str:
    """Normalize action mode names to {abs, delta, rel}."""
    mode = str(mode).lower()
    if mode in {"absolute", "raw"}:
        mode = "abs"
    if mode not in {"abs", "delta", "rel"}:
        mode = "abs"
    return mode


class ModalityConfig(BaseModel):
    """Configuration for a modality."""

    delta_indices: list[int]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""


class LeRobotSingleDataset(Dataset):
    """
    Base dataset class for LeRobot that supports sharding.
    """
    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        video_backend: str = "decord",
        video_backend_kwargs: dict | None = None,
        transforms: ComposedModalityTransform | None = None,
        delete_pause_frame: bool = False,
        data_cfg = None,
        **kwargs,
    ):
        """
        Initialize the dataset.

        Args:
            dataset_path (Path | str): The path to the dataset.
            modality_configs (dict[str, ModalityConfig]): The configuration for each modality. The keys are the modality names, and the values are the modality configurations.
                See `ModalityConfig` for more details.
            video_backend (str): Backend for video reading.
            video_backend_kwargs (dict): Keyword arguments for the video backend when initializing the video reader.
            transforms (ComposedModalityTransform): The transforms to apply to the dataset.
            embodiment_tag (EmbodimentTag): Overload the embodiment tag for the dataset. e.g. define it as "new_embodiment"
        """
        # first check if the path directory exists
        self.data_cfg = data_cfg
        self._train_image_sizes = parse_train_image_sizes(data_cfg)
        if self._train_image_sizes is not None and getattr(self, "img_resize", None) is not None:
            raise ValueError("train_image_sizes requires original decoded images; disable cached img_resize")
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        # indict letobot version
        self._lerobot_version =  self.data_cfg.get("lerobot_version", "v2.0") #self._indict_lerobot_version(**kwargs)

        self._action_mode = None
        self._action_mode_state_map = {}
        self._action_mode_apply_keys = None

        self.delete_pause_frame = delete_pause_frame

        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.video_backend_kwargs = video_backend_kwargs if video_backend_kwargs is not None else {}
        self.transforms = (
            transforms if transforms is not None else ComposedModalityTransform(transforms=[])
        )

        self._dataset_path = Path(dataset_path)
        self._dataset_name = self._dataset_path.name
        if isinstance(embodiment_tag, EmbodimentTag):
            self.tag = embodiment_tag.value
        else:
            self.tag = embodiment_tag

        self._init_action_mode()
        self._metadata = self._get_metadata(EmbodimentTag(self.tag))

        # LeRobot-specific config
        self._lerobot_modality_meta = self._get_lerobot_modality_meta()
        self._lerobot_info_meta = self._get_lerobot_info_meta()
        self._data_path_pattern = self._get_data_path_pattern()
        self._video_path_pattern = self._get_video_path_pattern()
        self._chunk_size = self._get_chunk_size()
        self._tasks = self._get_tasks()
        # self._episodes = self._get_episode_info() # TODO why we need this func
        self.curr_traj_data = None
        self.curr_traj_id = None

        self._trajectory_ids, self._trajectory_lengths = self._get_trajectories()
        self._exclude_episodes = self._load_exclude_episodes()
        if self._exclude_episodes:
            self._trajectory_ids, self._trajectory_lengths = self._apply_exclude_episodes_filter(
                self._trajectory_ids, self._trajectory_lengths, self._exclude_episodes
            )
        # Process-local cache of video paths known to be unreadable. Shared across
        # __getitem__ retries inside one DataLoader worker to avoid hammering the
        # same truncated MP4 (moov atom not found) hundreds of times per rank.
        self._bad_video_paths: set[str] = set()
        self._modality_keys = self._get_modality_keys()
        self._delta_indices = self._get_delta_indices()
        self._all_steps = self._get_all_steps()
        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)

        print(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")


        # Check if the dataset is valid
        self._check_integrity()


    @property
    def dataset_path(self) -> Path:
        """The path to the dataset that contains the METADATA_FILENAME file."""
        return self._dataset_path

    @property
    def metadata(self) -> DatasetMetadata:
        """The metadata for the dataset, loaded from metadata.json in the dataset directory"""
        return self._metadata

    @property
    def trajectory_ids(self) -> np.ndarray:
        """The trajectory IDs in the dataset, stored as a 1D numpy array of strings."""
        return self._trajectory_ids

    @property
    def trajectory_lengths(self) -> np.ndarray:
        """The trajectory lengths in the dataset, stored as a 1D numpy array of integers.
        The order of the lengths is the same as the order of the trajectory IDs.
        """
        return self._trajectory_lengths

    @property
    def all_steps(self) -> list[tuple[int, int]]:
        """The trajectory IDs and base indices for all steps in the dataset.
        Example:
            self.trajectory_ids: [0, 1, 2]
            self.trajectory_lengths: [3, 2, 4]
            return: [
                ("traj_0", 0), ("traj_0", 1), ("traj_0", 2),
                ("traj_1", 0), ("traj_1", 1),
                ("traj_2", 0), ("traj_2", 1), ("traj_2", 2), ("traj_2", 3)
            ]
        """
        return self._all_steps

    @property
    def modality_keys(self) -> dict:
        """The modality keys for the dataset. The keys are the modality names, and the values are the keys for each modality.

        Example: {
            "video": ["video.image_side_0", "video.image_side_1"],
            "state": ["state.eef_position", "state.eef_rotation"],
            "action": ["action.eef_position", "action.eef_rotation"],
            "language": ["language.human.task"],
            "timestamp": ["timestamp"],
            "reward": ["reward"],
        }
        """
        return self._modality_keys

    @property
    def delta_indices(self) -> dict[str, np.ndarray]:
        """The delta indices for the dataset. The keys are the modality.key, and the values are the delta indices for each modality.key."""
        return self._delta_indices

    @property
    def dataset_name(self) -> str:
        """The name of the dataset."""
        return self._dataset_name

    @property
    def lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_modality_meta

    @property
    def lerobot_info_meta(self) -> dict:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_info_meta

    @property
    def data_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._data_path_pattern

    @property
    def video_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._video_path_pattern

    @property
    def chunk_size(self) -> int:
        """The chunk size for the LeRobot dataset."""
        return self._chunk_size

    @property
    def tasks(self) -> pd.DataFrame:
        """The tasks for the dataset."""
        return self._tasks

    def _get_metadata(self, embodiment_tag: EmbodimentTag) -> DatasetMetadata:
        """Get the metadata for the dataset.

        Returns:
            dict: The metadata for the dataset.
        """

        # 1. Modality metadata
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"
        # 1.1. State and action modalities
        simplified_modality_meta: dict[str, dict] = {}
        with open(modality_meta_path, "r") as f:
            source_modality_meta = json.load(f)
        le_modality_meta = LeRobotModalityMetadata.model_validate(source_modality_meta)
        for modality in ["state", "action"]:
            simplified_modality_meta[modality] = {}
            le_state_action_meta: dict[str, LeRobotStateActionMetadata] = getattr(
                le_modality_meta, modality
            )
            for subkey in le_state_action_meta:
                rotation_type = le_state_action_meta[subkey].rotation_type
                stats_profile = self.data_cfg.get("stats_profile") if self.data_cfg else None
                if subkey == "gmr_root_rot" and stats_profile == "local_root":
                    # Some datasets omit the quaternion label. The root-frame
                    # transform already requires 4D wxyz; only canonicalize this
                    # exact contract and keep incompatible representations an error.
                    source = source_modality_meta[modality][subkey]
                    if (
                        le_state_action_meta[subkey].end - le_state_action_meta[subkey].start != 4
                        or source.get("quaternion_order", "wxyz") != "wxyz"
                        or getattr(rotation_type, "value", rotation_type) not in {None, "quaternion"}
                    ):
                        raise ValueError(
                            f"The local_root profile requires {modality}.gmr_root_rot to be a 4D wxyz quaternion"
                        )
                    rotation_type = "quaternion"
                state_action_dtype = np.dtype(le_state_action_meta[subkey].dtype)
                if np.issubdtype(state_action_dtype, np.floating):
                    continuous = True
                else:
                    continuous = False
                simplified_modality_meta[modality][subkey] = {
                    "absolute": le_state_action_meta[subkey].absolute,
                    "rotation_type": rotation_type,
                    "shape": [
                        le_state_action_meta[subkey].end - le_state_action_meta[subkey].start
                    ],
                    "continuous": continuous,
                }

        # 1.2. Video modalities
        le_info_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        assert (
            le_info_path.exists()
        ), f"Please provide a {LE_ROBOT_INFO_FILENAME} file in {self.dataset_path}"
        with open(le_info_path, "r") as f:
            le_info = json.load(f)
        simplified_modality_meta["video"] = {}
        selected_video_keys = None
        if "video" in self.modality_configs:
            selected_video_keys = {
                key.split(".", 1)[1] if key.startswith("video.") else key
                for key in self.modality_configs["video"].modality_keys
            }
        for new_key in le_modality_meta.video:
            if selected_video_keys is not None and new_key not in selected_video_keys:
                continue
            original_key = le_modality_meta.video[new_key].original_key
            if original_key is None:
                original_key = new_key
            le_video_meta = le_info["features"][original_key]
            height = le_video_meta["shape"][le_video_meta["names"].index("height")]
            width = le_video_meta["shape"][le_video_meta["names"].index("width")]
            # Different LeRobot dataset versions have different keys for the number of channels and fps
            try:
                channels = le_video_meta["shape"][le_video_meta["names"].index("channel")]
                fps = le_video_meta["video_info"]["video.fps"]
            except (ValueError, KeyError):
                # channels = le_video_meta["shape"][le_video_meta["names"].index("channels")]
                channels = le_video_meta["info"]["video.channels"]
                fps = le_video_meta["info"]["video.fps"]
            simplified_modality_meta["video"][new_key] = {
                "resolution": [width, height],
                "channels": channels,
                "fps": fps,
            }


        # 2. Dataset statistics
        def is_main():
            return (not dist.is_initialized()) or dist.get_rank() == 0
        
        action_mode = _normalize_action_mode(self.data_cfg.get("action_mode", "abs") if self.data_cfg else "abs")
        # Optional named statistics profile (e.g. "local_root") with custom action encoding.
        stats_profile = self.data_cfg.get("stats_profile", None) if self.data_cfg else None
        stats_profile = str(stats_profile) if stats_profile else None
        le_statistics_by_mode = None

        stats_path = self.dataset_path / LE_ROBOT_STATS_FILENAME
        using_external_stats = False
        if self.data_cfg:
            unified_stats_path = self.data_cfg.get("unified_stats_path", None)
            if unified_stats_path:
                stats_path = Path(str(unified_stats_path)).expanduser().resolve()
                using_external_stats = True
        tmp_path = stats_path.with_suffix(".tmp")
        
        # ---------- all rank try to read  ----------
        if stats_path.exists():
            try:
                with open(stats_path, "r") as f:
                    le_statistics = json.load(f)
                if any(k in le_statistics for k in ["abs", "delta", "rel"]):
                    le_statistics_by_mode = le_statistics
                else:
                    cleaned = {k: v for k, v in le_statistics.items() if not str(k).startswith("__")}
                    le_statistics_by_mode = {"abs": cleaned}
            except Exception as e:
                print(
                    f"[RANK {os.environ.get('RANK', 'NA')}] "
                    f"Failed to load dataset statistics ({e}), rebuilding..."
                )
                le_statistics_by_mode = None

        if using_external_stats:
            if le_statistics_by_mode is None:
                raise FileNotFoundError(
                    f"Unified stats path is configured but cannot be loaded: {stats_path}"
                )
            requested_mode = stats_profile or action_mode
            if requested_mode not in le_statistics_by_mode:
                available = [
                    key for key in le_statistics_by_mode.keys() if not str(key).startswith("__")
                ]
                raise ValueError(
                    f"Unified stats file {stats_path} does not contain requested "
                    f"stats profile/mode {requested_mode!r}; available={available}. "
                    "Run the matching stats preparation script before training."
                )


        computed_any = False
        if not using_external_stats:
            raise FileNotFoundError(
                "use_unified_stats is required. Refusing to compute statistics "
                f"during training; expected an existing file at {stats_path}"
            )

        # Frozen external validation reads existing shared statistics on every
        # rank. Its loader must not introduce metadata collectives or writes.
        skip_metadata_barrier = using_external_stats and bool(
            self.data_cfg and self.data_cfg.get("skip_metadata_barrier", False) is True
        )
        if dist.is_initialized() and not skip_metadata_barrier:
            dist.barrier()
        
        # ---------- all rank read again ----------
        if not is_main() or computed_any:
            with open(stats_path, "r") as f:
                le_statistics_by_mode = json.load(f)

        # Validate selected mode stats
        if stats_profile and stats_profile in le_statistics_by_mode:
            selected_mode = stats_profile
        elif action_mode in le_statistics_by_mode:
            selected_mode = action_mode
        else:
            selected_mode = "abs"
        le_statistics = le_statistics_by_mode[selected_mode]
        for stat in le_statistics.values():
            DatasetStatisticalValues.model_validate(stat)


        dataset_statistics = {}
        for our_modality in ["state", "action"]:
            dataset_statistics[our_modality] = {}
            for subkey in simplified_modality_meta[our_modality]:
                dataset_statistics[our_modality][subkey] = {}
                state_action_meta = le_modality_meta.get_key_meta(f"{our_modality}.{subkey}")
                assert isinstance(state_action_meta, LeRobotStateActionMetadata)
                le_modality = state_action_meta.original_key
                for stat_name in le_statistics[le_modality]:
                    indices = np.arange(
                        state_action_meta.start,
                        state_action_meta.end,
                    )
                    stat = np.array(le_statistics[le_modality][stat_name])
                    dataset_statistics[our_modality][subkey][stat_name] = stat[indices].tolist()

        # 3. Full dataset metadata
        metadata = DatasetMetadata(
            statistics=dataset_statistics,  # type: ignore
            modalities=simplified_modality_meta,  # type: ignore
            embodiment_tag=embodiment_tag,
        )

        return metadata

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the trajectories in the dataset."""
        # Get trajectory lengths, IDs, and whitelist from dataset metadata
        # v2.0
        if self._lerobot_version == "v2.0":
            file_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
            with open(file_path, "r") as f:
                episode_metadata = [json.loads(line) for line in f]
            # Retain only metadata fields used by matching episode rules.
            # Whole-component repetition needs no metadata dictionaries.
            sampling_fields = sampling_metadata_fields(self.dataset_name, self.data_cfg)
            if sampling_fields:
                self.trajectory_ids_to_metadata = {
                    int(episode["episode_index"]): {
                        "episode_index": int(episode["episode_index"]),
                        **{key: _sampling_metadata_value(episode[key]) for key in sampling_fields if key in episode},
                    }
                    for episode in episode_metadata
                }
                if len(self.trajectory_ids_to_metadata) != len(episode_metadata):
                    raise ValueError(f"{self.dataset_name}: duplicate episode_index in metadata")
            trajectory_ids = []
            trajectory_lengths = []
            for episode in episode_metadata:
                trajectory_ids.append(episode["episode_index"])
                trajectory_lengths.append(episode["length"])
            trajectory_ids = np.array(trajectory_ids)
            trajectory_lengths = np.array(trajectory_lengths)
            return self._apply_episode_split_filter(trajectory_ids, trajectory_lengths)
        # v3.0
        elif self._lerobot_version == "v3.0":
            file_paths = sorted(list((self.dataset_path).glob(LE_ROBOT3_EPISODE_FILENAME)))
            sampling_fields = sampling_metadata_fields(self.dataset_name, self.data_cfg)
            trajectory_ids = []
            trajectory_lengths = []
            # data_chunck_index = []
            # data_file_index = []
            # vido_from_index = []
            self.trajectory_ids_to_metadata = {}
            for file_path in file_paths:
                episodes_data = pd.read_parquet(file_path)
                timestamp_cols = [
                    c
                    for c in episodes_data.columns
                    if str(c).startswith("videos/") and str(c).endswith("/from_timestamp")
                ]
                for index, episode in episodes_data.iterrows():
                    trajectory_ids.append(episode["episode_index"])
                    trajectory_lengths.append(episode["length"])

                    from_timestamps = {}
                    for col in timestamp_cols:
                        value = episode[col]
                        if pd.isna(value):
                            continue
                        # videos/{video_key}/from_timestamp -> {video_key}
                        video_key = str(col)[len("videos/") : -len("/from_timestamp")]
                        from_timestamps[video_key] = float(value)

                    # TODO auto map key? just map to file_path and file_from_index
                    episode_meta = {
                        "data/chunk_index": episode["data/chunk_index"],
                        "data/file_index": episode["data/file_index"],
                        "data/file_from_index": index,
                        "videos/from_timestamps": from_timestamps,
                        **{key: _sampling_metadata_value(episode[key]) for key in sampling_fields if key in episode},
                    }
                    self.trajectory_ids_to_metadata[trajectory_ids[-1]] = episode_meta

            # The saved index can be read directly here.
            trajectory_ids = np.array(trajectory_ids)
            trajectory_lengths = np.array(trajectory_lengths)
            return self._apply_episode_split_filter(trajectory_ids, trajectory_lengths)

    def _apply_episode_split_filter(
        self, trajectory_ids: np.ndarray, trajectory_lengths: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter episodes by read-time split policy (does not modify source data)."""
        if self.data_cfg is None:
            return trajectory_ids, trajectory_lengths

        policy = self.data_cfg.get("episode_split_policy")
        split = str(self.data_cfg.get("episode_split", "train")).lower()
        if policy is None or len(trajectory_ids) == 0:
            return trajectory_ids, trajectory_lengths

        if policy == "last_episode_per_dataset":
            max_episode = int(np.max(trajectory_ids))
            if split == "test":
                keep = trajectory_ids == max_episode
            else:
                keep = trajectory_ids != max_episode
            validation_desc = f"held-out episode_index={max_episode}"
        elif policy == "stride":
            # Deterministic modulo hold-out: episode_index % val_stride == 0 is
            # the test/val split, everything else is train. train and test never
            # share an episode, so this is a true hold-out for eval.
            val_stride = int(self.data_cfg.get("val_stride", 1000))
            if val_stride <= 0:
                raise ValueError(f"episode_split_policy=stride requires val_stride>0, got {val_stride}")
            is_validation_episode = (trajectory_ids % val_stride) == 0
            if split in ("test", "val"):
                keep = is_validation_episode
            else:
                keep = ~is_validation_episode
            validation_desc = f"val_stride={val_stride} (validation episode_index %% {val_stride} == 0)"
        else:
            return trajectory_ids, trajectory_lengths

        filtered_ids = trajectory_ids[keep]
        filtered_lengths = trajectory_lengths[keep]
        print(
            f"[{self.dataset_name}] episode_split={split} policy={policy}: "
            f"kept {len(filtered_ids)}/{len(trajectory_ids)} episodes ({validation_desc})"
        )
        return filtered_ids, filtered_lengths

    def _resolve_exclude_episodes_path(self) -> Path | None:
        """Locate exclude_episodes.json produced by scan_lerobot_videos.py."""
        candidates: list[Path] = []
        if self.data_cfg is not None:
            cfg_path = self.data_cfg.get("exclude_episodes_path")
            if cfg_path:
                candidates.append(Path(str(cfg_path)))
        candidates.extend(
            [
                self.dataset_path / "meta" / "exclude_episodes.json",
                self.dataset_path / "meta" / "video_scan" / "exclude_episodes.json",
            ]
        )
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _load_exclude_episodes(self) -> set[int]:
        """Load episode indices that must be skipped due to corrupt videos."""
        enabled = True
        if self.data_cfg is not None:
            enabled = self.data_cfg.get("exclude_bad_episodes", True) not in ["False", False, 0, "0"]
        if not enabled:
            return set()

        path = self._resolve_exclude_episodes_path()
        if path is None:
            return set()

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[{self.dataset_name}] failed to load exclude episodes from {path}: {exc}")
            return set()

        if isinstance(payload, list):
            episode_indices = payload
        elif isinstance(payload, dict):
            episode_indices = payload.get("episode_indices", [])
        else:
            print(f"[{self.dataset_name}] unsupported exclude_episodes format: {path}")
            return set()

        exclude = {int(x) for x in episode_indices}
        print(
            f"[{self.dataset_name}] loaded {len(exclude)} exclude episodes from {path}"
        )
        return exclude

    def _apply_exclude_episodes_filter(
        self,
        trajectory_ids: np.ndarray,
        trajectory_lengths: np.ndarray,
        exclude_episodes: set[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not exclude_episodes or len(trajectory_ids) == 0:
            return trajectory_ids, trajectory_lengths
        keep = np.array([int(ep) not in exclude_episodes for ep in trajectory_ids], dtype=bool)
        filtered_ids = trajectory_ids[keep]
        filtered_lengths = trajectory_lengths[keep]
        print(
            f"[{self.dataset_name}] exclude_bad_episodes: "
            f"removed {int((~keep).sum())}/{len(trajectory_ids)} episodes, "
            f"kept {len(filtered_ids)}"
        )
        if len(filtered_ids) == 0:
            raise RuntimeError(
                f"[{self.dataset_name}] all episodes were excluded by exclude_episodes. "
                "The video scan likely found systemic MP4 corruption (moov atom missing). "
                "Re-export videos before training."
            )
        return filtered_ids, filtered_lengths

    def _get_all_steps(self) -> CompactStepIndex:
        """Get the trajectory IDs and base indices for all steps in the dataset.

        Returns:
            list[tuple[str, int]]: A list of (trajectory_id, base_index) tuples.
        """
        def is_main():
            return (not dist.is_initialized()) or dist.get_rank() == 0
    
        config_key = self._get_steps_config_key()
        legacy_steps_filename = f"steps_data_index_{config_key}.pkl"
        legacy_steps_path = self.dataset_path / "meta" / legacy_steps_filename
        compact_steps_filename = f"steps_data_index_{config_key}_compact.pkl"
        compact_steps_path = self.dataset_path / "meta" / compact_steps_filename
        rank, _, world_size = _distributed_rank_info()
    
        if compact_steps_path.exists():
            try:
                start_time = time.time()
                with open(compact_steps_path, "rb") as f:
                    cached_data = pickle.load(f)
                if (
                    cached_data.get("config_key") == config_key
                    and cached_data.get("steps", {}).get("format") == "compact_step_index_v1"
                ):
                    steps = CompactStepIndex.from_cache_payload(cached_data["steps"])
                    _rank_log(
                        f"[cache-hit] loaded compact steps for {self.dataset_name} "
                        f"from {compact_steps_path.name}: "
                        f"steps={len(steps):,}, trajectories={len(steps.trajectory_ids):,}, "
                        f"elapsed={time.time() - start_time:.1f}s"
                    )
                    return steps
                _rank_log(f"compact steps cache key mismatch for {self.dataset_name}, rebuilding")
            except Exception as e:
                _rank_log(f"failed to load compact steps cache ({e}), will rebuild")
    
        if is_main():
            start_time = time.time()
            if legacy_steps_path.exists():
                _rank_log(
                    f"compact steps cache missing; converting legacy cache for "
                    f"{self.dataset_name}: {legacy_steps_path}"
                )
                with open(legacy_steps_path, "rb") as f:
                    legacy_data = pickle.load(f)
                if legacy_data.get("config_key") != config_key:
                    _rank_log(
                        f"legacy steps cache key mismatch for {self.dataset_name}; "
                        "rebuilding compact index"
                    )
                    steps = self._get_all_steps_single_process()
                else:
                    steps = self._compact_steps_from_legacy(legacy_data["steps"])
                    del legacy_data
                    gc.collect()
            else:
                _rank_log(
                    f"[cache-miss] no compact steps cache for {self.dataset_name} "
                    f"(expected {compact_steps_path.name}); building now"
                )
                steps = self._get_all_steps_single_process()
    
            cache_data = {
                "config_key": config_key,
                "steps": steps.to_cache_payload(),
                "num_trajectories": len(self.trajectory_ids),
                "total_steps": len(steps),
                "computed_timestamp": pd.Timestamp.now().isoformat(),
                "delete_pause_frame": self.delete_pause_frame,
            }
    
            compact_steps_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = compact_steps_path.with_suffix(".tmp")
    
            with open(tmp_path, "wb") as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, compact_steps_path)
    
            _rank_log(
                f"[cache-built] compact steps saved to {compact_steps_path}: "
                f"steps={len(steps):,}, trajectories={len(steps.trajectory_ids):,}, "
                f"elapsed={time.time() - start_time:.1f}s"
            )
    
        if dist.is_initialized():
            _rank_log(
                f"entering barrier after compact steps cache prepare for {self.dataset_name}"
            )
            dist.barrier()
            _rank_log(
                f"leaving barrier after compact steps cache prepare for {self.dataset_name}"
            )
    
        start_time = time.time()
        with open(compact_steps_path, "rb") as f:
            cached_data = pickle.load(f)
        steps = CompactStepIndex.from_cache_payload(cached_data["steps"])
        if rank == 0 or world_size <= 16:
            _rank_log(
                f"loaded compact steps after barrier for {self.dataset_name}: "
                f"steps={len(steps):,}, trajectories={len(steps.trajectory_ids):,}, "
                f"elapsed={time.time() - start_time:.1f}s"
            )
        return steps

    def _compact_steps_from_legacy(self, all_steps: Sequence[tuple[int, int]]) -> CompactStepIndex:
        """Convert legacy per-step tuples into a compact trajectory-length index."""
        lengths: dict[int, int] = {}
        order: list[int] = []
        for trajectory_id, base_index in all_steps:
            trajectory_id = int(trajectory_id)
            if trajectory_id not in lengths:
                lengths[trajectory_id] = 0
                order.append(trajectory_id)
            lengths[trajectory_id] = max(lengths[trajectory_id], int(base_index) + 1)
        return CompactStepIndex(order, [lengths[trajectory_id] for trajectory_id in order])

    def _get_steps_config_key(self) -> str:
        """Generate a configuration key for steps caching."""
        config_dict = {
            "delete_pause_frame": self.delete_pause_frame,
            "dataset_name": self.dataset_name,
        }
        if self.data_cfg is not None:
            config_dict["episode_split_policy"] = self.data_cfg.get("episode_split_policy")
            config_dict["episode_split"] = self.data_cfg.get("episode_split", "train")
            config_dict["val_stride"] = self.data_cfg.get("val_stride")
        # Invalidate steps cache when the exclude list changes.
        exclude_path = self._resolve_exclude_episodes_path()
        if exclude_path is not None and exclude_path.is_file():
            try:
                stat = exclude_path.stat()
                config_dict["exclude_episodes"] = (
                    str(exclude_path),
                    int(stat.st_mtime_ns),
                    int(stat.st_size),
                    len(getattr(self, "_exclude_episodes", set()) or set()),
                )
            except OSError:
                config_dict["exclude_episodes"] = str(exclude_path)
        config_str = str(sorted(config_dict.items()))
        return hashlib.md5(config_str.encode()).hexdigest()[:12]


    def _get_all_steps_single_process(self) -> CompactStepIndex:
        """Build a compact step index in a single process."""
        step_trajectory_ids: list[int] = []
        step_trajectory_lengths: list[int] = []
        skipped_trajectories = 0
        processed_trajectories = 0
        
        # Check if language modality is configured
        has_language_modality = 'language' in self.modality_keys and len(self.modality_keys['language']) > 0
        trust_metadata_language = bool(
            self.data_cfg is not None
            and self.data_cfg.get("trust_metadata_language", False)
        )
        if has_language_modality and trust_metadata_language:
            # Large finalized datasets already validate non-empty episode task
            # metadata.  Re-opening one Parquet per episode merely to repeat
            # that check makes first-time startup scale with episode count and
            # is prohibitively slow for million-episode unions.  This opt-in
            # path builds the exact same compact index from the trajectory
            # metadata loaded during initialization.  Callers must validate
            # episodes.jsonl before enabling it.
            _rank_log(
                f"[metadata-fast-path] {self.dataset_name}: trusting validated "
                f"episode language metadata; building compact steps for "
                f"{len(self.trajectory_ids):,} episodes without per-trajectory "
                "Parquet reads"
            )
            return CompactStepIndex(self.trajectory_ids, self.trajectory_lengths)
        if not has_language_modality:
            # No language modality means the per-episode Parquet re-read below
            # validates nothing: the compact index is fully determined by the
            # trajectory metadata (ids + lengths) already loaded at init. Reading
            # one Parquet per episode here is pure overhead and scales with
            # episode count (prohibitively slow for million-episode unions), so
            # short-circuit to the metadata-derived index.
            _rank_log(
                f"[metadata-fast-path] {self.dataset_name}: no language modality "
                f"to validate; building compact steps for "
                f"{len(self.trajectory_ids):,} episodes without per-trajectory "
                "Parquet reads"
            )
            return CompactStepIndex(self.trajectory_ids, self.trajectory_lengths)
        # Slow path: one Parquet open per episode to re-validate language. This
        # scales with episode count and is prohibitively slow for large unions;
        # prefer trust_metadata_language=true (see the fast path above).
        _rank_log(
            f"[parquet-scan-path] {self.dataset_name}: building compact steps by "
            f"reading one Parquet per episode for {len(self.trajectory_ids):,} "
            "episodes (SLOW; set datasets.vla_data.trust_metadata_language=true "
            "to skip once episodes.jsonl is validated)"
        )
        # TODO why trajectory_length here, why not use data length?
        for trajectory_id, trajectory_length in tqdm(zip(self.trajectory_ids, self.trajectory_lengths), total=len(self.trajectory_ids), desc="Getting All Step"):
            try:
                if self._lerobot_version == "v2.0":
                    data = self.get_trajectory_data(trajectory_id)
                elif self._lerobot_version == "v3.0":
                    data = self.get_trajectory_data_lerobot_v3(trajectory_id)
                
                trajectory_skipped = False
            
                # Check if trajectory has valid language instruction (if language modality is configured)
                if has_language_modality:
                    self.curr_traj_data = data  # Set current trajectory data for get_language to work

                    language_instruction = self.get_language(trajectory_id, self.modality_keys['language'][0], 0)
                    if not language_instruction or language_instruction[0] == "":
                        print(f"Skipping trajectory {trajectory_id} due to empty language instruction")
                        skipped_trajectories += 1
                        trajectory_skipped = True
                        continue

            except Exception as e:
                print(f"Skipping trajectory {trajectory_id} due to read error: {e}")
                skipped_trajectories += 1
                trajectory_skipped = True
                continue
        
            if not trajectory_skipped:
                processed_trajectories += 1
                step_trajectory_ids.append(int(trajectory_id))
                step_trajectory_lengths.append(int(trajectory_length))
                
        # Print summary statistics
        print(f"Single-process summary: Processed {processed_trajectories} trajectories, skipped {skipped_trajectories} empty trajectories")
        all_steps = CompactStepIndex(step_trajectory_ids, step_trajectory_lengths)
        print(f"Total steps: {len(all_steps)} from {len(self.trajectory_ids)} trajectories")
                   
        return all_steps

    def _get_position_and_gripper_values(self, data: pd.DataFrame) -> tuple[list, list]:
        """Get position and gripper values based on available columns in the dataset."""
        # Get action keys from modality_keys
        action_keys = self.modality_keys.get('action', [])
        
        # Extract position data
        delta_position_values = None
        position_candidates = ['delta_eef_position']
        coordinate_candidates = ['x', 'y', 'z']
        
        # First try combined position fields
        for pos_key in position_candidates:
            full_key = f"action.{pos_key}"
            if full_key in action_keys:
                try:
                    # Get the lerobot key for this modality
                    le_action_cfg = self.lerobot_modality_meta.action
                    subkey = pos_key
                    if subkey in le_action_cfg:
                        le_key = le_action_cfg[subkey].original_key or subkey
                        if le_key in data.columns:
                            data_array = np.stack(data[le_key])
                            le_indices = np.arange(le_action_cfg[subkey].start, le_action_cfg[subkey].end)
                            filtered_data = data_array[:, le_indices]
                            delta_position_values = filtered_data.tolist()
                            break
                except Exception:
                    continue
        
        # If combined fields not found, try individual x,y,z coordinates
        if delta_position_values is None:
            x_data, y_data, z_data = None, None, None
            for coord in coordinate_candidates:
                full_key = f"action.{coord}"
                if full_key in action_keys:
                    try:
                        le_action_cfg = self.lerobot_modality_meta.action
                        if coord in le_action_cfg:
                            le_key = le_action_cfg[coord].original_key or coord
                            if le_key in data.columns:
                                data_array = np.stack(data[le_key])
                                le_indices = np.arange(le_action_cfg[coord].start, le_action_cfg[coord].end)
                                coord_data = data_array[:, le_indices].flatten()
                                if coord == 'x':
                                    x_data = coord_data
                                elif coord == 'y':
                                    y_data = coord_data
                                elif coord == 'z':
                                    z_data = coord_data
                    except Exception:
                        continue
            
            if x_data is not None and y_data is not None and z_data is not None:
                delta_position_values = np.column_stack((x_data, y_data, z_data)).tolist()
        
        if delta_position_values is None:
            # Fallback to the old hardcoded approach if metadata approach fails
            if 'action.delta_eef_position' in data.columns:
                delta_position_values = data['action.delta_eef_position'].to_numpy().tolist()
            elif all(col in data.columns for col in ['action.x', 'action.y', 'action.z']):
                x_vals = data['action.x'].to_numpy()
                y_vals = data['action.y'].to_numpy() 
                z_vals = data['action.z'].to_numpy()
                delta_position_values = np.column_stack((x_vals, y_vals, z_vals)).tolist()
            else:
                raise ValueError(f"No suitable position columns found. Available columns: {data.columns.tolist()}")
        
        # Extract gripper data
        gripper_values = None
        gripper_candidates = ['gripper_close', 'gripper']
        
        for grip_key in gripper_candidates:
            full_key = f"action.{grip_key}"
            if full_key in action_keys:
                try:
                    le_action_cfg = self.lerobot_modality_meta.action
                    if grip_key in le_action_cfg:
                        le_key = le_action_cfg[grip_key].original_key or grip_key
                        if le_key in data.columns:
                            data_array = np.stack(data[le_key])
                            le_indices = np.arange(le_action_cfg[grip_key].start, le_action_cfg[grip_key].end)
                            gripper_data = data_array[:, le_indices].flatten()
                            gripper_values = gripper_data.tolist()
                            break
                except Exception:
                    continue
        
        if gripper_values is None:
            # Fallback to the old hardcoded approach if metadata approach fails
            if 'action.gripper_close' in data.columns:
                gripper_values = data['action.gripper_close'].to_numpy().tolist()
            elif 'action.gripper' in data.columns:
                gripper_values = data['action.gripper'].to_numpy().tolist()
            else:
                raise ValueError(f"No suitable gripper columns found. Available columns: {data.columns.tolist()}")
        
        return delta_position_values, gripper_values

    def _get_modality_keys(self) -> dict:
        """Get the modality keys for the dataset.
        The keys are the modality names, and the values are the keys for each modality.
        See property `modality_keys` for the expected format.
        """
        modality_keys = defaultdict(list)
        for modality, config in self.modality_configs.items():
            modality_keys[modality] = config.modality_keys
        return modality_keys

    def _get_delta_indices(self) -> dict[str, np.ndarray]:
        """Restructure the delta indices to use modality.key as keys instead of just the modalities."""
        delta_indices: dict[str, np.ndarray] = {}
        for config in self.modality_configs.values():
            for key in config.modality_keys:
                delta_indices[key] = np.array(config.delta_indices)
        return delta_indices

    def _init_action_mode(self) -> None:
        if self.data_cfg is None:
            self._action_mode = "abs"
            return

        action_mode = self.data_cfg.get("action_mode", "abs")
        if action_mode is None:
            action_mode = "abs"
        action_mode = str(action_mode).lower()
        if action_mode in {"absolute", "raw"}:
            action_mode = "abs"
        if action_mode not in {"abs", "delta", "rel"}:
            raise ValueError(f"Invalid action_mode: {action_mode}. Expected one of: abs, delta, rel.")
        self._action_mode = action_mode

        apply_keys = self.data_cfg.get("action_mode_apply_keys", None)
        if apply_keys:
            normalized = []
            for key in apply_keys:
                key = str(key)
                if not key.startswith("action."):
                    key = f"action.{key}"
                normalized.append(key)
            self._action_mode_apply_keys = normalized

        state_map = self.data_cfg.get("action_mode_state_map", {}) or {}
        normalized_map = {}
        for action_key, state_key in state_map.items():
            action_key = str(action_key)
            state_key = str(state_key)
            if not action_key.startswith("action."):
                action_key = f"action.{action_key}"
            if not state_key.startswith("state."):
                state_key = f"state.{state_key}"
            normalized_map[action_key] = state_key
        self._action_mode_state_map = normalized_map

    def _infer_state_key_for_action(self, action_key: str) -> str | None:
        if action_key in self._action_mode_state_map:
            return self._action_mode_state_map[action_key]

        if not action_key.startswith("action."):
            return None
        base = action_key.replace("action.", "", 1)
        if f"state.{base}" in self.modality_keys.get("state", []):
            return f"state.{base}"
        return None

    def _apply_action_mode(self, data: dict) -> dict:
        if self._action_mode in (None, "abs"):
            return data

        action_keys = self._action_mode_apply_keys or self.modality_keys.get("action", [])
        for action_key in action_keys:
            if action_key not in data:
                print(f"[WARNING] Action key {action_key} not found in data")
                continue
            state_key = self._infer_state_key_for_action(action_key)

            # for safety, check if the state key is valid
            if state_key is None or state_key not in data:
                continue

            action_values = np.asarray(data[action_key])
            state_values = np.asarray(data[state_key])
            if action_values.ndim != 2 or state_values.ndim != 2:
                raise ValueError(
                    f"Expected 2D arrays for action/state, got {action_key}: {action_values.shape}, {state_key}: {state_values.shape}"
                )
            if action_values.shape[1] != state_values.shape[1]:
                raise ValueError(
                    f"Action/state dim mismatch for {action_key} vs {state_key}: {action_values.shape} vs {state_values.shape}"
                )

            state0 = state_values[0]
            if self._action_mode == "delta":
                out = action_values.copy()
                if len(out) > 1:
                    out[1:] = action_values[1:] - action_values[:-1]
                out[0] = action_values[0] - state0
            elif self._action_mode == "rel":
                out = action_values - state0
            else:
                out = action_values

            data[action_key] = out

        return data

    def _get_lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """Get the metadata for the LeRobot dataset."""
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"
        with open(modality_meta_path, "r") as f:
            modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        return modality_meta

    def _get_lerobot_info_meta(self) -> dict:
        """Get the metadata for the LeRobot dataset."""
        info_meta_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        with open(info_meta_path, "r") as f:
            info_meta = json.load(f)
        return info_meta

    def _get_data_path_pattern(self) -> str:
        """Get the data path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["data_path"]

    def _get_video_path_pattern(self) -> str:
        """Get the video path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["video_path"]

    def _get_chunk_size(self) -> int:
        """Get the chunk size for the LeRobot dataset."""
        return self.lerobot_info_meta["chunks_size"]

    def _get_tasks(self) -> pd.DataFrame:
        """Get the tasks for the dataset."""
        if self._lerobot_version == "v2.0":
            tasks_path = self.dataset_path / LE_ROBOT_TASKS_FILENAME
            with open(tasks_path, "r") as f:
                tasks = [json.loads(line) for line in f]
            df = pd.DataFrame(tasks)
            return df.set_index("task_index")
        
        elif self._lerobot_version == "v3.0":
            tasks_path = self.dataset_path / LE_ROBOT3_TASKS_FILENAME
            df = pd.read_parquet(tasks_path)
            df = df.reset_index()  # Turn the index into a column, usually named "index".
            df = df.rename(columns={'index': 'task'})  # Rename that column to "task".
            df = df[['task_index', 'task']]  # Keep this column order.
            return df
    def _check_integrity(self):
        """Use the config to check if the keys are valid and detect silent data corruption."""
        ERROR_MSG_HEADER = f"Error occurred in initializing dataset {self.dataset_name}:\n"

        for modality_config in self.modality_configs.values():
            for key in modality_config.modality_keys:
                if key == "lapa_action" or key == "dream_actions":
                    continue  # no need for any metadata for lapa actions because it comes normalized
                # Check if the key is valid
                try:
                    self.lerobot_modality_meta.get_key_meta(key)
                except Exception as e:
                    raise ValueError(
                        ERROR_MSG_HEADER + f"Unable to find key {key} in modality metadata:\n{e}"
                    )

    def _transforms_metadata(self, metadata: DatasetMetadata) -> DatasetMetadata:
        """Combine shared statistics with this component's decoded video sizes."""
        if metadata is self.metadata:
            # Initial schema-producing transforms must still be able to update
            # this component's state/action metadata before mixture assembly.
            return metadata
        # VideoToTensor/VideoCrop need this component's actual image dimensions,
        # not the representative dimensions stored in merged metadata. Isolate
        # all subsequent transform mutations from other mixture components.
        component_metadata = metadata.model_copy(deep=True)
        component_metadata.modalities.video = copy.deepcopy(self.metadata.modalities.video)
        return component_metadata

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set shared normalization and component-specific video metadata."""
        self.transforms.set_metadata(self._transforms_metadata(metadata))

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = epoch

    def __len__(self) -> int:
        """Get the total number of data points in the dataset.

        Returns:
            int: the total number of data points in the dataset.
        """
        return len(self.all_steps)

    def __str__(self) -> str:
        """Get the description of the dataset."""
        return f"{self.dataset_name} ({len(self)} steps)"


    def __getitem__(self, index: int) -> dict:
        """Get the data for a single step in a trajectory.

        Args:
            index (int): The index of the step to get.

        Returns:
            dict: The data for the step.
        """
        trajectory_id, base_index = self.all_steps[index]
        raw_data = self.get_step_data(trajectory_id, base_index)
        data = self.transforms(raw_data)
        return self._pack_sample(data)

    def _pack_sample(self, data: dict) -> dict:
        """Pack transformed modality data into training sample format."""
        prim_images = []
        wrist_views = []
        raw_prim_images = []
        raw_wrist_views = []
        include_raw_image_for_log = (
            self.data_cfg is not None
            and self.data_cfg.get("include_raw_image_for_log", False) not in ["False", False]
        )
        for video_key in self.modality_keys["video"]:
            image = data[video_key][0]
            raw_image = Image.fromarray(image)
            image = raw_image.resize(choose_image_size(getattr(self, "_train_image_sizes", None)))
            if "wrist" not in video_key:
                prim_images.append(image)
                if include_raw_image_for_log:
                    raw_prim_images.append(raw_image)
            else:
                wrist_views.append(image)
                if include_raw_image_for_log:
                    raw_wrist_views.append(raw_image)
        all_images = prim_images + wrist_views
        raw_all_images = raw_prim_images + raw_wrist_views

        language = data[self.modality_keys["language"][0]][0]
        action = []
        for action_key in self.modality_keys["action"]:
            # A transform may consume (pop) an auxiliary modality key, e.g. an
            # override feature that is fused into another channel; such keys are
            # read from the dataset but must not be concatenated into the packed
            # action vector.
            if action_key not in data:
                continue
            action.append(data[action_key])
        action = np.concatenate(action, axis=1).astype(np.float16)

        sample = {
            "action": action,
            "image": all_images,
            "lang": language,
            "language": language,
        }
        # Carry the per-timestep action validity mask (1.0 real, 0.0 tail/front
        # padding) injected by get_step_data. Shape (T,), aligned with the packed
        # action time dimension. Consumed by frameworks that support masked
        # action loss (e.g. Qwen); harmless for those that ignore it.
        if "action_loss_mask" in data:
            sample["action_loss_mask"] = np.asarray(
                data["action_loss_mask"], dtype=np.float32
            )
        if include_raw_image_for_log:
            sample["raw_image"] = raw_all_images

        if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ["False", False]:
            state = []
            for state_key in self.modality_keys["state"]:
                # Skip auxiliary state keys consumed by a transform (see the
                # action branch above).
                if state_key not in data:
                    continue
                state.append(data[state_key])
            state = np.concatenate(state, axis=1).astype(np.float16)
            sample["state"] = state

        return sample

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        """Get the RAW data for a single step in a trajectory. No transforms are applied.

        Args:
            trajectory_id (int): The name of the trajectory.
            base_index (int): The base step index in the trajectory.

        Returns:
            dict: The RAW data for the step.

        Example return:
            {
                "video": {
                    "video.image_side_0": [B, T, H, W, C],
                    "video.image_side_1": [B, T, H, W, C],
                },
                "state": {
                    "state.eef_position": [B, T, state_dim],
                    "state.eef_rotation": [B, T, state_dim],
                },
                "action": {
                    "action.eef_position": [B, T, action_dim],
                    "action.eef_rotation": [B, T, action_dim],
                },
            }
        """
        data = {}
        # Get the data for all modalities # just for action base data
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        # TODO: The logic below is poorly implemented. Data reading should be directly based on curr_traj_data.
        for modality in self.modality_keys:
            # Get the data corresponding to each key in the modality
            for key in self.modality_keys[modality]:
                data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
        data = self._apply_action_mode(data)
        # Attach a per-timestep validity mask for the packed action chunk so the
        # loss can skip synthetic tail padding (see _compute_action_loss_mask).
        # Stored under a reserved key that passes through the modality transforms
        # untouched and is consumed by _pack_sample.
        data["action_loss_mask"] = self._compute_action_loss_mask(trajectory_id, base_index)
        return data

    def _compute_action_loss_mask(self, trajectory_id: int, base_index: int) -> np.ndarray:
        """Per-timestep validity mask for the packed action chunk.

        Returns a ``float32`` array of shape ``(T,)`` aligned with the packed
        action time dimension: ``1.0`` for real timesteps and ``0.0`` for
        front/end padded timesteps. This mirrors the padding decision in
        ``retrieve_data_and_pad`` (``step_indices`` outside ``[0, episode_len)``
        are synthetic padding). All action keys share the same ``delta_indices``,
        so the first action key defines ``T``.

        Padded tail timesteps are ``first_last`` / ``zero`` filled and would
        otherwise supervise a fake "hold/zero" action chunk, which manifests as
        stall-like near-zero action chunks at inference. Masking them out of the
        flow-matching loss removes that supervision without changing chunk shape.
        """
        action_keys = self.modality_keys.get("action", [])
        if not action_keys:
            return np.ones((0,), dtype=np.float32)
        key = action_keys[0]
        step_indices = self.delta_indices[key] + base_index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        max_length = self.trajectory_lengths[trajectory_index]
        valid = (step_indices >= 0) & (step_indices < max_length)
        return valid.astype(np.float32)

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        """Get the data for a trajectory."""
        if self._lerobot_version == "v2.0":
        
            if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
                return self.curr_traj_data
            else:
                chunk_index = self.get_episode_chunk(trajectory_id)
                parquet_path = self.dataset_path / self.data_path_pattern.format(
                    episode_chunk=chunk_index, episode_index=trajectory_id
                )
                assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
                return pd.read_parquet(parquet_path)
        elif self._lerobot_version == "v3.0":
            return self.get_trajectory_data_lerobot_v3(trajectory_id)
    
    def get_trajectory_data_lerobot_v3(self, trajectory_id: int) -> pd.DataFrame:
        """Get the data for a trajectory from lerobot v3."""
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data
        else: #TODO check detail later
            episode_meta = self.trajectory_ids_to_metadata[trajectory_id]
            chunk_index = episode_meta["data/chunk_index"]
            file_index = self.get_episode_file_index(trajectory_id)
            # file_from_index = self.get_episode_file_from_index(trajectory_id)
            
            
            parquet_path = self.dataset_path / self.data_path_pattern.format(
                chunk_index=chunk_index, file_index=file_index
            )
            assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
            file_data = pd.read_parquet(parquet_path)
            
            # filter by trajectory_id
            episode_data = file_data.loc[file_data["episode_index"] == trajectory_id].copy()
            return episode_data


    def get_trajectory_index(self, trajectory_id: int) -> int:
        """Get the index of the trajectory in the dataset by the trajectory ID.
        This is useful when you need to get the trajectory length or sampling weight corresponding to the trajectory ID.

        Args:
            trajectory_id (str): The ID of the trajectory.

        Returns:
            int: The index of the trajectory in the dataset.
        """
        trajectory_indices = np.where(self.trajectory_ids == trajectory_id)[0]
        if len(trajectory_indices) != 1:
            raise ValueError(
                f"Error finding trajectory index for {trajectory_id}, found {trajectory_indices=}"
            )
        return trajectory_indices[0]

    def get_episode_chunk(self, ep_index: int) -> int:
        """Get the chunk index for an episode index."""
        return ep_index // self.chunk_size
    def get_episode_file_index(self, ep_index: int) -> int:
        """Get the file index for an episode index."""
        episode_meta = self.trajectory_ids_to_metadata[ep_index]
        return episode_meta["data/file_index"]
    
    def get_episode_file_from_index(self, ep_index: int) -> int:
        """Get the file from index for an episode index."""
        episode_meta = self.trajectory_ids_to_metadata[ep_index]
        return episode_meta["data/file_from_index"]


    def retrieve_data_and_pad(
        self,
        array: np.ndarray,
        step_indices: np.ndarray,
        max_length: int,
        padding_strategy: str = "first_last",
    ) -> np.ndarray:
        """Retrieve the data from the dataset and pad it if necessary.
        Args:
            array (np.ndarray): The array to retrieve the data from.
            step_indices (np.ndarray): The step indices to retrieve the data for.
            max_length (int): The maximum length of the data.
            padding_strategy (str): The padding strategy, either "first" or "last".
        """
        # Get the padding indices
        front_padding_indices = step_indices < 0
        end_padding_indices = step_indices >= max_length
        padding_positions = np.logical_or(front_padding_indices, end_padding_indices)
        # Retrieve the data with the non-padding indices
        # If there exists some padding, Given T step_indices, the shape of the retrieved data will be (T', ...) where T' < T
        raw_data = array[step_indices[~padding_positions]]
        assert isinstance(raw_data, np.ndarray), f"{type(raw_data)=}"
        # This is the shape of the output, (T, ...)
        if raw_data.ndim == 1:
            expected_shape = (len(step_indices),)
        else:
            expected_shape = (len(step_indices), *array.shape[1:])

        # Pad the data
        output = np.zeros(expected_shape)
        # Assign the non-padded data
        output[~padding_positions] = raw_data
        # If there exists some padding, pad the data
        if padding_positions.any():
            if padding_strategy == "first_last":
                # Use first / last step data to pad
                front_padding_data = array[0]
                end_padding_data = array[-1]
                output[front_padding_indices] = front_padding_data
                output[end_padding_indices] = end_padding_data
            elif padding_strategy == "zero":
                # Use zero padding
                output[padding_positions] = 0
            else:
                raise ValueError(f"Invalid padding strategy: {padding_strategy}")
        return output

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        chunk_index = self.get_episode_chunk(trajectory_id)
        original_key = self.lerobot_modality_meta.video[key].original_key
        if original_key is None:
            original_key = key
        if self._lerobot_version == "v2.0":
            video_filename = self.video_path_pattern.format(
                episode_chunk=chunk_index, episode_index=trajectory_id, video_key=original_key
            )
        elif self._lerobot_version == "v3.0":
            episode_meta = self.trajectory_ids_to_metadata[trajectory_id]
            video_filename = self.video_path_pattern.format(
                video_key=original_key,
                chunk_index=episode_meta["data/chunk_index"],
                file_index=episode_meta["data/file_index"],
            )
        return self.dataset_path / video_filename

    def get_video(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the video frames for a trajectory by a base index.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (str): The ID of the trajectory.
            key (str): The key of the video.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The video frames for the trajectory and frame indices. Shape: (T, H, W, C)
        """
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # print(f"{step_indices=}")
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Ensure the indices are within the valid range
        # This is equivalent to padding the video with extra frames at the beginning and end
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        # Get the sub-key
        key = key.replace("video.", "")
        video_path = self.get_video_path(trajectory_id, key)
        # Get the action/state timestamps for each frame in the video
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert "timestamp" in self.curr_traj_data.columns, f"No timestamp found in {trajectory_id=}"
        timestamp: np.ndarray = self.curr_traj_data["timestamp"].to_numpy()
        # Get the corresponding video timestamps from the step indices
        video_timestamp = timestamp[step_indices]
        if self._lerobot_version == "v3.0":
            episode_meta = self.trajectory_ids_to_metadata.get(trajectory_id, {})
            from_timestamps = episode_meta.get("videos/from_timestamps", {})
            original_video_key = self.lerobot_modality_meta.video[key].original_key
            if original_video_key is None:
                original_video_key = key
            from_timestamp = float(from_timestamps.get(original_video_key, 0.0))
            video_timestamp = video_timestamp + from_timestamp

        return get_frames_by_timestamps(
            video_path.as_posix(),
            video_timestamp,
            video_backend=self.video_backend, # TODO
            video_backend_kwargs=self.video_backend_kwargs,
        )

    def get_state_or_action(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the state or action data for a trajectory by a base index.
        If the step indices are out of range, pad with the data:
            if the data is stored in absolute format, pad with the first or last step data;
            otherwise, pad with zero.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The data for the trajectory and step indices.
        """
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]
        assert key.startswith(modality + "."), f"{key} must start with {modality + '.'}, got {key}"
        # Get the sub-key, e.g. state.joint_angles -> joint_angles
        key = key.replace(modality + ".", "")
        # Get the lerobot key
        le_state_or_action_cfg = getattr(self.lerobot_modality_meta, modality)
        le_key = le_state_or_action_cfg[key].original_key
        if le_key is None:
            le_key = key
        # Get the data array, shape: (T, D)
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert le_key in self.curr_traj_data.columns, f"No {le_key} found in {trajectory_id=}"
        data_array: np.ndarray = np.stack(self.curr_traj_data[le_key])  # type: ignore
        if data_array.ndim == 1:
            # Scalar columns (e.g. observation.pelvis_height_rootfoot, shape [1]
            # stored per-frame as a scalar) stack to (T,); treat as (T, 1).
            data_array = data_array[:, None]
        assert data_array.ndim == 2, f"Expected 2D array, got key {le_key} is{data_array.shape} array"
        le_indices = np.arange(
            le_state_or_action_cfg[key].start,
            le_state_or_action_cfg[key].end,
        )
        data_array = data_array[:, le_indices]
        # Get the state or action configuration
        state_or_action_cfg = getattr(self.metadata.modalities, modality)[key]

        # Pad the data
        return self.retrieve_data_and_pad(
            array=data_array,
            step_indices=step_indices,
            max_length=max_length,
            padding_strategy="first_last" if state_or_action_cfg.absolute else "zero",
        )

    def get_language(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> list[str]:
        """Get the language annotation data for a trajectory by step indices.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            key (str): The key of the annotation.
            base_index (int): The base index of the trajectory.

        Returns:
            list[str]: The annotation data for the trajectory and step indices. If no matching data is found, return empty strings.
        """
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]
        # Get the end times corresponding to the closest indices
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_length - 1)
        # Get the annotations
        task_indices: list[int] = []
        assert key.startswith(
            "annotation."
        ), f"Language key must start with 'annotation.', got {key}"
        subkey = key.replace("annotation.", "")
        annotation_meta = self.lerobot_modality_meta.annotation
        assert annotation_meta is not None, f"Annotation metadata is None for {subkey}"
        assert (
            subkey in annotation_meta
        ), f"Annotation key {subkey} not found in metadata, available annotation keys: {annotation_meta.keys()}"
        subkey_meta = annotation_meta[subkey]
        original_key = subkey_meta.original_key
        if original_key is None:
            original_key = key
        for i in range(len(step_indices)): # 
            # task_indices.append(self.curr_traj_data[original_key][step_indices[i]].item())
            value = self.curr_traj_data[original_key].iloc[step_indices[i]] # TODO check v2.0 
            task_indices.append(value if isinstance(value, (int, float)) else value.item())

        return self.tasks.loc[task_indices]["task"].tolist()

    def get_data_by_modality(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ):
        """Get the data corresponding to the modality for a trajectory by a base index.
        This method will call the corresponding helper method based on the modality.
        See the helper methods for more details.
        NOTE: For the language modality, the data is padded with empty strings if no matching data is found.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.
        """
        if modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        elif modality == "state" or modality == "action":
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        elif modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        else:
            raise ValueError(f"Invalid modality: {modality}")

    def _save_dataset_statistics_(self, save_path: Path | str, format: str = "json") -> None:
        """
        Save dataset statistics to specified path in the required format.
        Only includes statistics for keys that are actually used in the dataset.
        Gripper-related keys will be placed at the end.
        
        Args:
            save_path (Path | str): Path to save the statistics file
            format (str): Save format, currently only supports "json"
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build the data structure to save
        statistics_data = {}
        
        # Get used modality keys
        used_action_keys, used_state_keys = get_used_modality_keys(self.modality_keys)
        
        # Organize statistics by tag
        tag = self.tag
        tag_stats = {}
        
        # Process action statistics (only for used keys)
        if hasattr(self.metadata.statistics, 'action') and self.metadata.statistics.action:
            action_stats = self.metadata.statistics.action
            
            # Filter to only include used action keys and reorder: non-gripper first, gripper last
            non_gripper_keys = []
            gripper_keys = []
            
            for key in action_stats.keys():
                if key in used_action_keys:
                    if "gripper" in key.lower():
                        gripper_keys.append(key)
                    else:
                        non_gripper_keys.append(key)
            
            # Reorder: non-gripper first, gripper last
            reordered_keys = non_gripper_keys + gripper_keys
            
            filtered_action_stats = {}
            for key in reordered_keys:
                filtered_action_stats[key] = action_stats[key]
            
            if filtered_action_stats:
                # Combine statistics from filtered action sub-keys
                combined_action_stats = combine_modality_stats(filtered_action_stats)
                
                # Add mask field based on whether it's gripper or not
                mask = generate_action_mask_for_used_keys(
                    self.metadata.modalities.action, filtered_action_stats.keys()
                )
                combined_action_stats["mask"] = mask
                
                tag_stats["action"] = combined_action_stats
        
        # Process state statistics (only for used keys)
        if hasattr(self.metadata.statistics, 'state') and self.metadata.statistics.state:
            state_stats = self.metadata.statistics.state
            
            # Filter to only include used state keys, optionally reorder gripper to end
            non_gripper_keys = []
            gripper_keys = []
            
            for key in state_stats.keys():
                if key in used_state_keys:
                    if "gripper" in key.lower():
                        gripper_keys.append(key)
                    else:
                        non_gripper_keys.append(key)
            
            # Reorder: non-gripper first, gripper last
            reordered_keys = non_gripper_keys + gripper_keys
            
            filtered_state_stats = {}
            for key in reordered_keys:
                filtered_state_stats[key] = state_stats[key]
            
            if filtered_state_stats:
                combined_state_stats = combine_modality_stats(filtered_state_stats)
                tag_stats["state"] = combined_state_stats
        
        # Add dataset counts
        tag_stats["num_transitions"] = len(self)
        tag_stats["num_trajectories"] = len(self.trajectory_ids)
        
        statistics_data[tag] = tag_stats
        
        # Save as JSON file
        if format.lower() == "json":
            if not str(save_path).endswith('.json'):
                save_path = save_path.with_suffix('.json')
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(statistics_data, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")
        
        print(f"Single dataset statistics saved to: {save_path}")
        print(f"Used action keys (reordered): {list(used_action_keys)}")
        print(f"Used state keys (reordered): {list(used_state_keys)}")


def safe_hash(input_tuple):
    # keep 128 bits of the hash
    tuple_string = repr(input_tuple).encode("utf-8")
    sha256 = hashlib.sha256()
    sha256.update(tuple_string)

    seed = int(sha256.hexdigest(), 16)

    return seed & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


class MixtureSpecElement(BaseModel):
    dataset_path: list[Path] | Path = Field(..., description="The path to the dataset.")
    dataset_weight: float = Field(..., description="The weight of the dataset in the mixture.")
    distribute_weights: bool = Field(
        default=False,
        description="Whether to distribute the weights of the dataset across all the paths. If True, the weights will be evenly distributed across all the paths.",
    )


# Helper functions for dataset statistics

def combine_modality_stats(modality_stats: dict) -> dict:
    """
    Combine statistics from all sub-keys under a modality.
    
    Args:
        modality_stats (dict): Statistics for a modality, containing multiple sub-keys.
                               Each sub-key contains DatasetStatisticalValues object.
        
    Returns:
        dict: Combined statistics
    """
    combined_stats = {
        "mean": [],
        "std": [],
        "max": [],
        "min": [],
        "q01": [],
        "q99": []
    }
    
    # Combine statistics in sub-key order
    for subkey in modality_stats.keys():
        subkey_stats = modality_stats[subkey]  # This is a DatasetStatisticalValues object
        
        # Convert DatasetStatisticalValues to dict-like access
        for stat_name in ["mean", "std", "max", "min", "q01", "q99"]:
            stat_value = getattr(subkey_stats, stat_name)
            if isinstance(stat_value, (list, tuple)):
                combined_stats[stat_name].extend(stat_value)
            else:
                # Handle NDArray case - convert to list
                if hasattr(stat_value, 'tolist'):
                    combined_stats[stat_name].extend(stat_value.tolist())
                else:
                    combined_stats[stat_name].append(float(stat_value))
    
    return combined_stats

def generate_action_mask_for_used_keys(action_modalities: dict, used_action_keys_ordered) -> list[bool]:
    """
    Generate mask based on action modalities, but only for used keys.
    Gripper-related are False, others are True.
    
    Args:
        action_modalities (dict): Configuration information for action modalities.
        used_action_keys_ordered: Iterable of actually used action keys in the correct order.
        
    Returns:
        list[bool]: List of mask values
    """
    mask = []
    
    # Generate mask in the same order as the statistics were combined
    for subkey in used_action_keys_ordered:
        if subkey in action_modalities:
            subkey_config = action_modalities[subkey]
            
            # Get dimension count from shape
            if hasattr(subkey_config, 'shape') and len(subkey_config.shape) > 0:
                dim_count = subkey_config.shape[0]
            else:
                dim_count = 1
            
            # Check if it's gripper-related
            is_gripper = "gripper" in subkey.lower()
            
            # Generate mask value for each dimension
            for _ in range(dim_count):
                mask.append(not is_gripper)  # gripper is False, others are True
    
    return mask

def get_used_modality_keys(modality_keys: dict) -> tuple[list, list]:
    """Extract used action and state keys from modality configuration."""
    used_action_keys = []
    used_state_keys = []
    
    # Extract action keys (remove "action." prefix)
    for action_key in modality_keys.get("action", []):
        if action_key.startswith("action."):
            clean_key = action_key.replace("action.", "")
            used_action_keys.append(clean_key)
    
    # Extract state keys (remove "state." prefix)  
    for state_key in modality_keys.get("state", []):
        if state_key.startswith("state."):
            clean_key = state_key.replace("state.", "")
            used_state_keys.append(clean_key)
    
    return used_action_keys, used_state_keys

class LeRobotMixtureDataset(Dataset):
    """
    A mixture of multiple datasets. This class samples a single dataset based on the dataset weights and then calls the `__getitem__` method of the sampled dataset.
    It is recommended to modify the single dataset class instead of this class.
    """

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        balance_dataset_weights: bool = True,
        balance_trajectory_weights: bool = True,
        seed: int = 42,
        metadata_config: dict = {
            "percentile_mixing_method": "min_max",
        },
        **kwargs,
    ):
        """
        Initialize the mixture dataset.

        Args:
            data_mixture (list[tuple[LeRobotSingleDataset, float]]): Datasets and their corresponding weights.
            mode (str): If "train", __getitem__ will return different samples every epoch; if "val" or "test", __getitem__ will return the same sample every epoch.
            balance_dataset_weights (bool): If True, the weight of dataset will be multiplied by the total trajectory length of each dataset.
            balance_trajectory_weights (bool): If True, sample trajectories within a dataset weighted by their length; otherwise, use equal weighting.
            seed (int): Random seed for sampling.
        """
        datasets: list[LeRobotSingleDataset] = []
        dataset_sampling_weights: list[float] = []
        for dataset, weight in data_mixture:
            # Check if dataset is valid and has data
            if len(dataset) == 0:
                print(f"Warning: Skipping empty dataset {dataset.dataset_name}")
                continue
            datasets.append(dataset)
            dataset_sampling_weights.append(weight)
        
        if len(datasets) == 0:
            raise ValueError("No valid datasets found in the mixture. All datasets are empty.")
        
        self.datasets = datasets
        self.balance_dataset_weights = balance_dataset_weights
        self.balance_trajectory_weights = balance_trajectory_weights
        self.seed = seed
        self.mode = mode
        self.data_cfg = kwargs["data_cfg"] if "data_cfg" in kwargs else None
        if mode != "train":
            for dataset in self.datasets:
                dataset._train_image_sizes = None

        # Set properties for sampling

        # 1. Sampling lengths, including optional per-component/episode repeats.
        # Original all_steps and its prewarm cache remain unchanged. Both the
        # component weight and within-component sampling must use these lengths
        # so each selected frame receives exactly the requested weight.
        rules = self.data_cfg.get("sampling_repeat_rules") if self.data_cfg is not None else None
        self._sampling_steps = [
            build_sampling_steps(dataset, mode, rules)
            for dataset in self.datasets
        ]
        self._dataset_lengths = np.array([len(steps) for steps in self._sampling_steps])
        print(f"Dataset lengths: {self._dataset_lengths}")
        for dataset, steps in zip(self.datasets, self._sampling_steps):
            if hasattr(steps, "rule_summaries"):
                for summary in steps.rule_summaries:
                    print(
                        f"[{dataset.dataset_name}] sampling rule {summary['name']} x{summary['repeat']}: "
                        f"{summary['selected_episode_count']} retained episodes, "
                        f"{summary['selected_step_count']} retained steps + "
                        f"{summary['extra_step_count']} extra sampling slots"
                    )

        # No additional metadata scans: summarize already built views and flag
        # misspelled patterns / labels before a long training run silently starts.
        self.sampling_rule_summaries = []
        if mode == "train":
            for rule in normalize_sampling_repeat_rules(rules):
                if rule["repeat"] == 1:
                    continue
                components = [dataset.dataset_name for dataset in self.datasets
                              if fnmatchcase(dataset.dataset_name, rule["dataset_pattern"])]
                selected_steps = sum(summary["selected_step_count"]
                                     for steps in self._sampling_steps
                                     for summary in getattr(steps, "rule_summaries", [])
                                     if summary["name"] == rule["name"])
                self.sampling_rule_summaries.append({"name": rule["name"], "repeat": rule["repeat"],
                                                     "components": components, "selected_step_count": selected_steps})
                if not components:
                    print(f"Warning: sampling rule {rule['name']} matched no components: {rule['dataset_pattern']}")
                elif not selected_steps:
                    print(f"Warning: sampling rule {rule['name']} matched no retained frames in {components}")

        # 2. Dataset sampling weights
        self._dataset_sampling_weights = np.array(dataset_sampling_weights)
        
        if self.balance_dataset_weights:
            self._dataset_sampling_weights *= self._dataset_lengths
        
        # Check for zero or negative weights before normalization
        if np.any(self._dataset_sampling_weights <= 0):
            print(f"Warning: Found zero or negative sampling weights: {self._dataset_sampling_weights}")
            # Set minimum weight to prevent division issues
            self._dataset_sampling_weights = np.maximum(self._dataset_sampling_weights, 1e-8)
        
        # Normalize weights
        weights_sum = self._dataset_sampling_weights.sum()
        if weights_sum == 0 or np.isnan(weights_sum):
            print(f"Error: Invalid weights sum: {weights_sum}")
            # Fallback to equal weights
            self._dataset_sampling_weights = np.ones(len(self.datasets)) / len(self.datasets)
            print(f"Fallback to equal weights")
        else:
            self._dataset_sampling_weights /= weights_sum

        # 3. Trajectory sampling weights
        self._trajectory_sampling_weights: list[np.ndarray] = []
        for i, dataset in enumerate(self.datasets):
            trajectory_sampling_weights = np.ones(len(dataset.trajectory_lengths))
            if self.balance_trajectory_weights:
                trajectory_sampling_weights *= dataset.trajectory_lengths
            
            # Check for zero or negative weights before normalization
            if np.any(trajectory_sampling_weights <= 0):
                print(f"Warning: Dataset {i} has zero or negative trajectory weights")
                trajectory_sampling_weights = np.maximum(trajectory_sampling_weights, 1e-8)
            
            # Normalize weights
            weights_sum = trajectory_sampling_weights.sum()
            if weights_sum == 0 or np.isnan(weights_sum):
                print(f"Error: Dataset {i} has invalid trajectory weights sum: {weights_sum}")
                # Fallback to equal weights
                trajectory_sampling_weights = np.ones(len(dataset.trajectory_lengths)) / len(dataset.trajectory_lengths)
            else:
                trajectory_sampling_weights /= weights_sum
            
            self._trajectory_sampling_weights.append(trajectory_sampling_weights)

        # 4. Primary dataset indices
        self._primary_dataset_indices = np.array(dataset_sampling_weights) == 1.0
        if not np.any(self._primary_dataset_indices):
            print(f"Warning: No dataset with weight 1.0 found. Original weights: {dataset_sampling_weights}")
            # Fallback: use the dataset(s) with maximum weight as primary
            max_weight = max(dataset_sampling_weights)
            self._primary_dataset_indices = np.array(dataset_sampling_weights) == max_weight
            print(f"Using datasets with maximum weight {max_weight} as primary: {self._primary_dataset_indices}")
            
        if not np.any(self._primary_dataset_indices):
            # This should never happen, but just in case
            print("Error: Still no primary dataset found. Using first dataset as primary.")
            self._primary_dataset_indices = np.zeros(len(self.datasets), dtype=bool)
            self._primary_dataset_indices[0] = True

        # Set the epoch and sample the first epoch
        self.set_epoch(0)

        self._sequential_step_sampling = True
        if self.data_cfg is not None:
            seq_cfg = self.data_cfg.get("sequential_step_sampling", True)
            self._sequential_step_sampling = seq_cfg not in ["False", False]

        self._step_order: list[np.ndarray] = []
        self._step_pos: list[int] = []
        if self._sequential_step_sampling:
            for steps in self._sampling_steps:
                self._step_order.append(np.arange(len(steps)))
                if self.mode == "train":
                    rng = np.random.default_rng(self.seed)
                    rng.shuffle(self._step_order[-1])
                self._step_pos.append(0)

        # Optional, config-gated sampling instrumentation.
        # Enable with datasets.vla_data.debug_step_sampling: true to trace whether
        # worker-local `_step_pos` resets/replays at virtual-epoch boundaries
        # (suspected root cause of the synchronized step-5200 loss jump).
        self._debug_step_sampling = False
        self._debug_step_sampling_every = 500
        if self.data_cfg is not None:
            self._debug_step_sampling = (
                self.data_cfg.get("debug_step_sampling", False) not in ["False", False]
            )
            self._debug_step_sampling_every = int(
                self.data_cfg.get("debug_step_sampling_every", 500)
            )
        self._debug_sample_calls = 0

        self.update_metadata(metadata_config)

    @property
    def dataset_lengths(self) -> np.ndarray:
        """The lengths of each dataset."""
        return self._dataset_lengths

    @property
    def dataset_sampling_weights(self) -> np.ndarray:
        """The sampling weights for each dataset."""
        return self._dataset_sampling_weights

    @property
    def trajectory_sampling_weights(self) -> list[np.ndarray]:
        """The sampling weights for each trajectory in each dataset."""
        return self._trajectory_sampling_weights

    @property
    def primary_dataset_indices(self) -> np.ndarray:
        """The indices of the primary datasets."""
        return self._primary_dataset_indices

    def __str__(self) -> str:
        dataset_descriptions = []
        for dataset, weight in zip(self.datasets, self.dataset_sampling_weights):
            dataset_description = {
                "Dataset": str(dataset),
                "Sampling weight": float(weight),
            }
            dataset_descriptions.append(dataset_description)
        return json.dumps({"Mixture dataset": dataset_descriptions}, indent=2)

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = epoch
        # self.sampled_steps = self.sample_epoch()

    def sample_step(self, index: int) -> tuple[LeRobotSingleDataset, int, int, dict]:
        """Sample a single step from the dataset.

        Returns ``(dataset, trajectory_id, base_index, meta)`` where ``meta`` is a
        lightweight sampling-provenance dict (see ``_sampling_meta`` in
        ``__getitem__``). ``meta`` is always returned; consumers may ignore it.
        """
        # return self.sampled_steps[index]

        # Set seed
        seed = index if self.mode != "train" else safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)

        # Sample dataset
        dataset_index = rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
        dataset = self.datasets[dataset_index]
        sampling_steps = self._sampling_steps[dataset_index]

        # Sample trajectory
        # trajectory_index = rng.choice(
        #     len(dataset.trajectory_ids), p=self.trajectory_sampling_weights[dataset_index]
        # )
        # trajectory_id = dataset.trajectory_ids[trajectory_index]

        # # Sample step
        # base_index = rng.choice(dataset.trajectory_lengths[trajectory_index])
        # return dataset, trajectory_id, base_index
        if len(sampling_steps) == 0:
            raise ValueError(f"Dataset {dataset.dataset_name} has no steps.")

        reshuffled = False
        consumed_step_pos = -1
        if not self._sequential_step_sampling:
            single_step_index = rng.choice(len(sampling_steps))
        else:
            step_pos = self._step_pos[dataset_index]
            if step_pos >= len(sampling_steps):
                order = np.arange(len(sampling_steps))
                if self.mode == "train":
                    seed = safe_hash((self.epoch, dataset_index, self.seed, step_pos))
                    rng = np.random.default_rng(seed)
                    rng.shuffle(order)
                self._step_order[dataset_index] = order
                step_pos = 0
                reshuffled = True

            single_step_index = self._step_order[dataset_index][step_pos]
            self._step_pos[dataset_index] = step_pos + 1
            consumed_step_pos = int(step_pos)
        sampling_slot_index = int(single_step_index)
        if hasattr(sampling_steps, "original_step_index"):
            single_step_index = sampling_steps.original_step_index(single_step_index)
        trajectory_id, base_index = dataset.all_steps[single_step_index]

        if self._debug_step_sampling:
            self._log_step_sampling(
                dataset_index=dataset_index,
                step_pos=self._step_pos[dataset_index] - 1
                if self._sequential_step_sampling
                else -1,
                single_step_index=int(single_step_index),
                trajectory_id=int(trajectory_id),
                base_index=int(base_index),
                reshuffled=reshuffled,
            )

        meta = {
            "dataset_index": int(dataset_index),
            "single_step_index": int(single_step_index),
            "trajectory_id": int(trajectory_id),
            "base_index": int(base_index),
            "step_pos": consumed_step_pos,
            "sequential": bool(self._sequential_step_sampling),
            "epoch": int(self.epoch),
            "item_index": int(index),
        }
        if hasattr(sampling_steps, "original_step_index"):
            meta["sampling_slot_index"] = sampling_slot_index
        return dataset, trajectory_id, base_index, meta

    def _log_step_sampling(
        self,
        *,
        dataset_index: int,
        step_pos: int,
        single_step_index: int,
        trajectory_id: int,
        base_index: int,
        reshuffled: bool,
    ) -> None:
        """Emit a compact sampling trace on global-rank-0 / worker-0 only.

        Always logs the first few calls and every reshuffle/reset (step_pos==0),
        plus a heartbeat every ``debug_step_sampling_every`` calls. This makes a
        worker restart (fresh ``_step_pos``) at an epoch boundary visible as a
        jump of ``step_pos`` back to ~0.
        """
        self._debug_sample_calls += 1

        # Restrict to global rank 0 to avoid 256x process log spam.
        if os.environ.get("RANK", "0") not in ("0", ""):
            return
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else -1
        if worker_info is not None and worker_id != 0:
            return

        calls = self._debug_sample_calls
        should_log = (
            calls <= 10
            or reshuffled
            or step_pos <= 2
            or (calls % self._debug_step_sampling_every == 0)
        )
        if not should_log:
            return

        print(
            f"[StepSampling] pid={os.getpid()} worker={worker_id} calls={calls} "
            f"epoch={self.epoch} ds={dataset_index} step_pos={step_pos} "
            f"order_idx={single_step_index} traj={trajectory_id} base={base_index} "
            f"reshuffled={int(reshuffled)}",
            flush=True,
        )

    _getitem_count = 0

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single trajectory and start index.

        Args:
            index (int): The index of the trajectory to get.

        Returns:
            dict: The data for the trajectory and start index.
        """
        LeRobotMixtureDataset._getitem_count += 1
        if LeRobotMixtureDataset._getitem_count % 1000 == 0:
            gc.collect()

        # Soft budget for ordinary IO glitches; hard budget for systemic corruption.
        # Video decode errors (moov atom not found, InvalidDataError, etc.) never
        # raise until hard_retries is exhausted, and known-bad paths are skipped
        # immediately so 256 ranks do not keep reopening the same truncated MP4s.
        max_retries = 10
        hard_retries = 64
        last_exception = None

        def _is_video_decode_error(exc: BaseException) -> bool:
            text = f"{type(exc).__name__}: {exc}".lower()
            needles = (
                "invaliddataerror",
                "moov atom not found",
                "invalid data found when processing input",
                "error opening",
                "unable to open video",
                "failed to open",
            )
            return any(needle in text for needle in needles)

        def _mark_bad_video(dataset: "LeRobotSingleDataset", trajectory_id: int) -> None:
            try:
                for video_key in dataset.modality_keys.get("video", []):
                    key = video_key.replace("video.", "")
                    path = str(dataset.get_video_path(trajectory_id, key))
                    dataset._bad_video_paths.add(path)
            except Exception:
                pass

        def _video_paths_ok(dataset: "LeRobotSingleDataset", trajectory_id: int) -> bool:
            for video_key in dataset.modality_keys.get("video", []):
                key = video_key.replace("video.", "")
                video_path = dataset.get_video_path(trajectory_id, key)
                path_str = str(video_path)
                if path_str in dataset._bad_video_paths:
                    return False
                if not os.path.exists(video_path):
                    dataset._bad_video_paths.add(path_str)
                    return False
            return True

        for attempt in range(hard_retries):
            try:
                # Resample until we land on an episode whose videos are not in the
                # local bad-path cache (and exist on disk).
                for _ in range(32):
                    dataset, trajectory_id, step, sampling_meta = self.sample_step(index)
                    if _video_paths_ok(dataset, trajectory_id):
                        break
                    index = random.randint(0, len(self) - 1)
                else:
                    raise RuntimeError(
                        "Unable to sample a step with a non-blacklisted video path. "
                        "Run scan_lerobot_videos.py and set exclude_episodes_path."
                    )

                raw_data = dataset.get_step_data(trajectory_id, step)
                data = dataset.transforms(raw_data)
                sample = dataset._pack_sample(data)
                sample["robot_tag"] = dataset.tag
                # Lightweight sampling provenance for GBS auditing (train side).
                # worker_id is only meaningful inside a DataLoader worker process.
                worker_info = torch.utils.data.get_worker_info()
                sampling_meta["worker_id"] = worker_info.id if worker_info is not None else -1
                try:
                    sampling_meta["rank"] = int(os.environ.get("RANK", "0"))
                except (TypeError, ValueError):
                    sampling_meta["rank"] = 0
                sample["_sampling_meta"] = sampling_meta
                return sample

            except Exception as e:
                last_exception = e
                try:
                    _mark_bad_video(dataset, trajectory_id)
                except Exception:
                    pass
                is_video_err = _is_video_decode_error(e)
                # For video corruption keep going past max_retries; only stop at hard_retries.
                give_up = attempt >= hard_retries - 1 or (
                    (not is_video_err) and attempt >= max_retries - 1
                )
                if not give_up:
                    if attempt < 3 or attempt % 8 == 0:
                        print(
                            f"Attempt {attempt + 1}/{hard_retries} failed for index {index}: {e}"
                        )
                        print("Retrying with new sample (skipping known-bad videos)...")
                    index = random.randint(0, len(self) - 1)
                else:
                    print(f"All {attempt + 1} attempts failed for index {index}")
                    print(f"Last error: {last_exception}")
                    raise last_exception

    def __len__(self) -> int:
        """Get the length of a single epoch in the mixture.

        Returns:
            int: The length of a single epoch in the mixture.
        """
        # Check for potential issues
        if len(self.datasets) == 0:
            return 0
            
        # Check if any dataset lengths are 0 or NaN
        if np.any(self.dataset_lengths == 0) or np.any(np.isnan(self.dataset_lengths)):
            print(f"Warning: Found zero or NaN dataset lengths: {self.dataset_lengths}")
            # Filter out zero/NaN length datasets
            valid_indices = (self.dataset_lengths > 0) & (~np.isnan(self.dataset_lengths))
            if not np.any(valid_indices):
                print("Error: All datasets have zero or NaN length")
                return 0
        else:
            valid_indices = np.ones(len(self.datasets), dtype=bool)
        
        # Check if any sampling weights are 0 or NaN
        if np.any(self.dataset_sampling_weights == 0) or np.any(np.isnan(self.dataset_sampling_weights)):
            print(f"Warning: Found zero or NaN sampling weights: {self.dataset_sampling_weights}")
            # Use only valid weights
            valid_weights = (self.dataset_sampling_weights > 0) & (~np.isnan(self.dataset_sampling_weights))
            valid_indices = valid_indices & valid_weights
            if not np.any(valid_indices):
                print("Error: All sampling weights are zero or NaN")
                return 0
        
        # Check primary dataset indices
        primary_and_valid = self.primary_dataset_indices & valid_indices
        if not np.any(primary_and_valid):
            print(f"Warning: No valid primary datasets found. Primary indices: {self.primary_dataset_indices}, Valid indices: {valid_indices}")
            # Fallback: use the largest valid dataset
            if np.any(valid_indices):
                max_length = self.dataset_lengths[valid_indices].max()
                print(f"Fallback: Using maximum dataset length: {max_length}")
                return int(max_length)
            else:
                return 0
        
        # Calculate the ratio and get max
        ratios = (self.dataset_lengths / self.dataset_sampling_weights)[primary_and_valid]
        
        # Check for NaN or inf in ratios
        if np.any(np.isnan(ratios)) or np.any(np.isinf(ratios)):
            print(f"Warning: Found NaN or inf in ratios: {ratios}")
            print(f"Dataset lengths: {self.dataset_lengths[primary_and_valid]}")
            print(f"Sampling weights: {self.dataset_sampling_weights[primary_and_valid]}")
            # Filter out invalid ratios
            valid_ratios = ratios[~np.isnan(ratios) & ~np.isinf(ratios)]
            if len(valid_ratios) == 0:
                print("Error: All ratios are NaN or inf")
                return 0
            max_ratio = valid_ratios.max()
        else:
            max_ratio = ratios.max()
        
        result = int(max_ratio)
        if result == 0:
            print(f"Warning: Dataset mixture length is 0")
        return result

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
        dataset_sampling_weights: list[float] | np.ndarray,
        percentile_mixing_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        """
        Computes overall statistics from per-task statistics using dataset sample weights.

        Args:
            per_task_stats: List of per-task statistics.
            Example format of one element in the per-task statistics list:
                {
                    "state.gripper": {
                        "min": [...],
                        "max": [...],
                        "mean": [...],
                        "std": [...],
                        "q01": [...],
                        "q99": [...],
                    },
                    ...
                }
            dataset_sampling_weights: List of sample weights for each task.
            percentile_mixing_method: The method to mix the percentiles, either "weighted_average" or "weighted_std".

        Returns:
            A dict of overall statistics per modality.
        """
        # Normalize the sample weights to sum to 1
        dataset_sampling_weights = np.array(dataset_sampling_weights)
        normalized_weights = dataset_sampling_weights / dataset_sampling_weights.sum()

        # Initialize overall statistics dict
        overall_stats: dict[str, dict[str, list[float]]] = {}

        # Get the list of modality keys
        modality_keys = per_task_stats[0].keys()

        for modality in modality_keys:
            # Number of dimensions (assuming consistent across tasks)
            num_dims = len(per_task_stats[0][modality]["mean"])

            # Initialize accumulators for means and variances
            weighted_means = np.zeros(num_dims)
            weighted_squares = np.zeros(num_dims)

            # Collect min, max, q01, q99 from all tasks
            min_list = []
            max_list = []
            q01_list = []
            q99_list = []

            for task_idx, task_stats in enumerate(per_task_stats):
                w_i = normalized_weights[task_idx]
                stats = task_stats[modality]
                means = np.array(stats["mean"])
                stds = np.array(stats["std"])

                # Update weighted sums for mean and variance
                weighted_means += w_i * means
                weighted_squares += w_i * (stds**2 + means**2)

                # Collect min, max, q01, q99
                min_list.append(stats["min"])
                max_list.append(stats["max"])
                q01_list.append(stats["q01"])
                q99_list.append(stats["q99"])

            # Compute overall mean
            overall_mean = weighted_means.tolist()

            # Compute overall variance and std deviation
            overall_variance = weighted_squares - weighted_means**2
            overall_std = np.sqrt(overall_variance).tolist()

            # Compute overall min and max per dimension
            overall_min = np.min(np.array(min_list), axis=0).tolist()
            overall_max = np.max(np.array(max_list), axis=0).tolist()

            # Compute overall q01 and q99 per dimension
            # Use weighted average of per-task quantiles
            q01_array = np.array(q01_list)
            q99_array = np.array(q99_list)
            if percentile_mixing_method == "weighted_average":
                weighted_q01 = np.average(q01_array, axis=0, weights=normalized_weights).tolist()
                weighted_q99 = np.average(q99_array, axis=0, weights=normalized_weights).tolist()
                # std_q01 = np.std(q01_array, axis=0).tolist()
                # std_q99 = np.std(q99_array, axis=0).tolist()
                # print(modality)
                # print(f"{std_q01=}, {std_q99=}")
                # print(f"{weighted_q01=}, {weighted_q99=}")
            elif percentile_mixing_method == "min_max":
                weighted_q01 = np.min(q01_array, axis=0).tolist()
                weighted_q99 = np.max(q99_array, axis=0).tolist()
            else:
                raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")

            # Store the overall statistics for the modality
            overall_stats[modality] = {
                "min": overall_min,
                "max": overall_max,
                "mean": overall_mean,
                "std": overall_std,
                "q01": weighted_q01,
                "q99": weighted_q99,
            }

        return overall_stats

    @staticmethod
    def merge_metadata(
        metadatas: list[DatasetMetadata],
        dataset_sampling_weights: list[float],
        percentile_mixing_method: str,
    ) -> DatasetMetadata:
        """Merge multiple metadata into one."""
        # Convert to dicts
        metadata_dicts = [metadata.model_dump(mode="json") for metadata in metadatas]
        # Create a new metadata dict
        merged_metadata = {}

        # Check all metadata have the same embodiment tag
        assert all(
            metadata.embodiment_tag == metadatas[0].embodiment_tag for metadata in metadatas
        ), "All metadata must have the same embodiment tag"
        merged_metadata["embodiment_tag"] = metadatas[0].embodiment_tag

        # Merge the dataset statistics
        dataset_statistics = {}
        dataset_statistics["state"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["state"] for m in metadata_dicts],
            dataset_sampling_weights=dataset_sampling_weights,
            percentile_mixing_method=percentile_mixing_method,
        )
        dataset_statistics["action"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["action"] for m in metadata_dicts],
            dataset_sampling_weights=dataset_sampling_weights,
            percentile_mixing_method=percentile_mixing_method,
        )
        merged_metadata["statistics"] = dataset_statistics

        # Merge the modality configs
        modality_configs = defaultdict(set)
        representative_configs = {}
        for metadata in metadata_dicts:
            for modality, configs in metadata["modalities"].items():
                representative_configs.setdefault(modality, configs)
                if modality == "video":
                    # Storage resolutions can differ within one embodiment.
                    # Camera keys, channels, fps and all state/action fields
                    # remain part of the compatibility contract. Component
                    # transforms receive their own sizes via the helper above.
                    configs = {
                        key: {field: value for field, value in config.items() if field != "resolution"}
                        for key, config in configs.items()
                    }
                modality_configs[modality].add(json.dumps(configs, sort_keys=True))
        merged_metadata["modalities"] = {}
        for modality, configs in modality_configs.items():
            # Check that all modality configs correspond to the same tag matches
            assert (
                len(configs) == 1
            ), f"Multiple modality configs for modality {modality}: {list(configs)}"
            merged_metadata["modalities"][modality] = representative_configs[modality]

        return DatasetMetadata.model_validate(merged_metadata)

    def update_metadata(self, metadata_config: dict, cached_statistics_path: Path | str | None = None) -> None:
        """
        Merge multiple metadatas into one and set the transforms with the merged metadata.

        Args:
            metadata_config (dict): Configuration for the metadata.
                "percentile_mixing_method": The method to mix the percentiles, either "weighted_average" or "min_max".
                    weighted_average: Use the weighted average of the percentiles using the weight used in sampling the datasets.
                    min_max: Use the min of the 1st percentile and max of the 99th percentile.
        """
        # If cached path is provided, try to load and apply
        if cached_statistics_path is not None:
            try:
                cached_stats = self.load_merged_statistics(cached_statistics_path)
                self.apply_cached_statistics(cached_stats)
                return
            except (FileNotFoundError, KeyError, ValidationError) as e:
                print(f"Failed to load cached statistics: {e}")
                print("Falling back to computing statistics from scratch...")

        self.tag = EmbodimentTag.NEW_EMBODIMENT.value
        self.merged_metadata: dict[str, DatasetMetadata] = {}
        # Group metadata by tag
        all_metadatas: dict[str, list[DatasetMetadata]] = {}
        for dataset in self.datasets:
            if dataset.tag not in all_metadatas:
                all_metadatas[dataset.tag] = []
            all_metadatas[dataset.tag].append(dataset.metadata)
        for tag, metadatas in all_metadatas.items():
            self.merged_metadata[tag] = self.merge_metadata(
                metadatas=metadatas,
                dataset_sampling_weights=self.dataset_sampling_weights.tolist(),
                percentile_mixing_method=metadata_config["percentile_mixing_method"],
            )
        for dataset in self.datasets:
            dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])

    def save_dataset_statistics(self, save_path: Path | str, format: str = "json") -> None:
        """
        Save merged dataset statistics to specified path in the required format.
        Only includes statistics for keys that are actually used in the datasets.
        Gripper-related keys will be placed at the end.
        
        Args:
            save_path (Path | str): Path to save the statistics file
            format (str): Save format, currently only supports "json"
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build the data structure to save
        statistics_data = {}
        
        # Collect actually used keys from all datasets
        all_used_action_keys = []
        all_used_state_keys = []
        
        for dataset in self.datasets:
            used_action_keys, used_state_keys = get_used_modality_keys(dataset.modality_keys)
            for used_action_key in used_action_keys:
                if used_action_key not in all_used_action_keys:
                    all_used_action_keys.append(used_action_key)
            for used_state_key in used_state_keys:
                if used_state_key not in all_used_state_keys:
                    all_used_state_keys.append(used_state_key)
        
        # Organize statistics by tag
        for tag, merged_metadata in self.merged_metadata.items():
            tag_stats = {}
            
            # Process action statistics
            if hasattr(merged_metadata.statistics, 'action') and merged_metadata.statistics.action:
                action_stats = merged_metadata.statistics.action
                
                # Filter and reorder keys - iterate in all_used_action_keys order
                non_gripper_keys = []
                gripper_keys = []
                
                for key in all_used_action_keys:
                    if key in action_stats:
                        non_gripper_keys.append(key)
                
                reordered_keys = non_gripper_keys + gripper_keys
                
                filtered_action_stats = {}
                for key in reordered_keys:
                    filtered_action_stats[key] = action_stats[key]
                
                if filtered_action_stats:
                    combined_action_stats = combine_modality_stats(filtered_action_stats)
                    
                    mask = generate_action_mask_for_used_keys(
                        merged_metadata.modalities.action, filtered_action_stats.keys()
                    )
                    combined_action_stats["mask"] = mask
                    
                    tag_stats["action"] = combined_action_stats
            
            # Process state statistics
            if hasattr(merged_metadata.statistics, 'state') and merged_metadata.statistics.state:
                state_stats = merged_metadata.statistics.state
                
                # Filter and reorder keys - iterate in all_used_state_keys order
                # Filter and reorder keys - iterate in all_used_state_keys order
                non_gripper_keys = []
                gripper_keys = []
                
                for key in all_used_state_keys:
                    if key in state_stats:
                        non_gripper_keys.append(key)
                
                reordered_keys = non_gripper_keys + gripper_keys
                
                filtered_state_stats = {}
                for key in reordered_keys:
                    filtered_state_stats[key] = state_stats[key]
                
                if filtered_state_stats:
                    combined_state_stats = combine_modality_stats(filtered_state_stats)
                    tag_stats["state"] = combined_state_stats
            
            # Add dataset counts
            tag_stats.update(self._get_dataset_counts(tag))
            
            statistics_data[tag] = tag_stats
        
        # Save file
        if format.lower() == "json":
            if not str(save_path).endswith('.json'):
                save_path = save_path.with_suffix('.json')
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(statistics_data, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")
        
        print(f"Merged dataset statistics saved to: {save_path}")
        print(f"Used action keys (reordered): {list(all_used_action_keys)}")
        print(f"Used state keys (reordered): {list(all_used_state_keys)}")


    def _combine_modality_stats(self, modality_stats: dict) -> dict:
        """Backward compatibility wrapper."""
        return combine_modality_stats(modality_stats)

    def _generate_action_mask_for_used_keys(self, action_modalities: dict, used_action_keys_ordered) -> list[bool]:
        """Backward compatibility wrapper."""
        return generate_action_mask_for_used_keys(action_modalities, used_action_keys_ordered)

    def _get_dataset_counts(self, tag: str) -> dict:
        """
        Get dataset count information for specified tag.
        
        Args:
            tag (str): embodiment tag
            
        Returns:
            dict: Dictionary containing num_transitions and num_trajectories
        """
        num_transitions = 0
        num_trajectories = 0
        
        # Count dataset information belonging to this tag
        for dataset in self.datasets:
            if dataset.tag == tag:
                num_transitions += len(dataset)
                num_trajectories += len(dataset.trajectory_ids)
        
        return {
            "num_transitions": num_transitions,
            "num_trajectories": num_trajectories
        }

    @classmethod
    def load_merged_statistics(cls, load_path: Path | str) -> dict:
        """
        Load merged dataset statistics from file.
        
        Args:
            load_path (Path | str): Path to the statistics file
            
        Returns:
            dict: Dictionary containing merged statistics
        """
        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Statistics file not found: {load_path}")
        
        if load_path.suffix.lower() == '.json':
            with open(load_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif load_path.suffix.lower() == '.pkl':
            import pickle
            with open(load_path, 'rb') as f:
                return pickle.load(f)
        else:
            raise ValueError(f"Unsupported file format: {load_path.suffix}")

    def apply_cached_statistics(self, cached_statistics: dict) -> None:
        """
        Apply cached statistics to avoid recomputation.
        
        Args:
            cached_statistics (dict): Statistics loaded from file
        """
        # Validate that cached statistics match current datasets
        if "metadata" in cached_statistics:
            cached_dataset_names = set(cached_statistics["metadata"]["dataset_names"])
            current_dataset_names = set(dataset.dataset_name for dataset in self.datasets)
            
            if cached_dataset_names != current_dataset_names:
                print("Warning: Cached statistics dataset names don't match current datasets.")
                print(f"Cached: {cached_dataset_names}")
                print(f"Current: {current_dataset_names}")
                return
        
        # Apply cached statistics
        self.merged_metadata = {}
        for tag, stats_data in cached_statistics.items():
            if tag == "metadata":  # Skip metadata field
                continue
                
            # Convert back to DatasetMetadata format
            metadata_dict = {
                "embodiment_tag": tag,
                "statistics": {
                    "action": {},
                    "state": {}
                },
                "modalities": {}
            }
            
            # Convert action statistics back
            if "action" in stats_data:
                action_data = stats_data["action"]
                # This is simplified - you may need to split back to sub-keys
                metadata_dict["statistics"]["action"] = action_data
            
            # Convert state statistics back
            if "state" in stats_data:
                state_data = stats_data["state"]
                metadata_dict["statistics"]["state"] = state_data
            
            self.merged_metadata[tag] = DatasetMetadata.model_validate(metadata_dict)
        
        # Update transforms metadata for each dataset
        for dataset in self.datasets:
            if dataset.tag in self.merged_metadata:
                dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])
        
        print(f"Applied cached statistics for {len(self.merged_metadata)} embodiment tags.")
