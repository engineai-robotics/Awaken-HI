# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0

"""Compute optional local-root statistics from training demonstrations only."""

from copy import deepcopy
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from posttrain.data.transform.root_frame import encode_local_root_from_reference
from scripts.preflight import check_component

from .dataset import HORIZON, TrainingSet


def _summarize(values: NDArray[np.float32]) -> dict[str, list[float]]:
    # Quantiles are computed per channel to bound temporary memory on large datasets.
    result = {name: [] for name in ("min", "max", "mean", "std", "q01", "q99")}
    for column in values.T:
        v = column.astype(np.float64)
        for name, value in zip(result, (v.min(), v.max(), v.mean(), v.std(), *np.quantile(v, [0.01, 0.99]))):
            result[name].append(float(value))
    return result


def compute_stats(data: TrainingSet) -> dict[str, Any]:
    """Compute exact 57D quantiles, using the observed yaw and position at each window start."""
    lengths = data.lengths
    check_component(data.root)
    frames = sum(lengths.values())
    state = np.empty((frames, 57), dtype=np.float32)
    action = np.empty_like(state)
    dp = np.empty((frames, 3), dtype=np.float32)
    offset = 0
    for episode, n in lengths.items():
        path = data.parquet_path(episode)
        columns = ["observation.state", "action", "episode_index"]
        table = pq.read_table(path, columns=columns)
        if n < 1 or len(table) != n or not np.all(table["episode_index"].to_numpy() == episode):
            raise ValueError(f"{path}: episode ID or length differs from metadata")
        for key, target in zip(columns[:2], (state, action)):
            values = np.stack(table[key].to_numpy())
            if values.shape != (n, 57) or not np.isfinite(values).all():
                raise ValueError(f"{path}: expected finite 57D {key}")
            target[offset : offset + n] = values
        # Start a new reference at each non-overlapping window, including the real tail.
        for start in range(offset, offset + n, HORIZON):
            window = slice(start, min(start + HORIZON, offset + n))
            dp[window], _, _, _ = encode_local_root_from_reference(
                action[window, 50:53], action[window, 53:57], state[start, 50:53], state[start, 53:57]
            )
        offset += n

    absolute = {"observation.state": _summarize(state), "action": _summarize(action)}
    local = deepcopy(absolute)
    for key, values in _summarize(dp).items():
        local["action"][key][50:53] = values
    return {
        "abs": absolute,
        "local_root": local,
        "__local_root_provenance__": {
            "method": "exact_full",
            "scope": "train",
            "state_ref": True,
            "chunk_size": HORIZON,
            "fps": 30,
            "num_files_ok": len(lengths),
            "num_dp_rows": frames,
            "train_selection_sha256": data.selection_hash(),
            "train_parquet_sha256": data.train_parquet_sha256(),
        },
    }
