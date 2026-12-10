"""Shared action MSE metrics for training-time and offline VLA eval.

Aligns with UniT ``eval_unit.py`` conventions:
- **masked**: only dimensions where ``action_mask == 1``
- **clamped**: masked MSE with per-dim |diff| above threshold zeroed before squaring
  (normalized space default threshold 1.0; unnormalized default 0.2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# UniT eval_unit.py thresholds
NORM_CLAMP_MAX_DIFF = 1.0
UNNORM_CLAMP_MAX_DIFF = 0.2


def align_pred_gt_arrays(
    pred: np.ndarray, gt: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align prediction and GT to common (T, D); return None if incompatible."""
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    if pred.ndim == 1:
        pred = pred[np.newaxis, :]
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]
    if pred.ndim != 2 or gt.ndim != 2 or pred.shape[1] != gt.shape[1]:
        return None
    min_t = min(pred.shape[0], gt.shape[0])
    if min_t <= 0:
        return None
    return pred[:min_t], gt[:min_t]


def _align_action_mask(action_mask: np.ndarray, t: int, d: int) -> np.ndarray:
    mask = np.asarray(action_mask, dtype=np.float32)
    if mask.ndim == 1:
        mask = mask[np.newaxis, :]
    mask = mask[:t, :d]
    if mask.shape[1] < d:
        pad = np.zeros((mask.shape[0], d - mask.shape[1]), dtype=np.float32)
        mask = np.concatenate([mask, pad], axis=1)
    return mask


def compute_action_mse_components(
    pred: np.ndarray,
    gt: np.ndarray,
    action_mask: Optional[np.ndarray] = None,
    *,
    clamp_max_diff: float = NORM_CLAMP_MAX_DIFF,
) -> dict[str, float]:
    """Return squared-error sums and element counts for raw / masked / clamped MSE."""
    aligned = align_pred_gt_arrays(pred, gt)
    if aligned is None:
        raise ValueError(f"shape mismatch: pred {np.asarray(pred).shape}, gt {np.asarray(gt).shape}")
    pred_a, gt_a = aligned
    diff = pred_a - gt_a
    t, d = diff.shape

    if action_mask is not None:
        mask = _align_action_mask(action_mask, t, d)
    else:
        mask = np.ones((t, d), dtype=np.float32)

    raw_sq = float(np.sum(diff**2))
    raw_n = int(diff.size)

    sq_masked = float(np.sum((diff**2) * mask))
    n_masked = float(mask.sum())

    abs_diff = np.abs(diff)
    diff_clamped = np.where(abs_diff > clamp_max_diff, 0.0, diff)
    sq_clamped = float(np.sum((diff_clamped**2) * mask))
    outlier_count = float(np.sum((abs_diff > clamp_max_diff) & (mask > 0)))

    return {
        "raw_sq": raw_sq,
        "raw_n": raw_n,
        "masked_sq": sq_masked,
        "masked_n": n_masked,
        "clamped_sq": sq_clamped,
        "outlier_count": outlier_count,
    }


@dataclass
class ActionMseAccumulator:
    """Distributed-safe accumulators for eval MSE variants."""

    squared_error_sum: float = 0.0
    num_elements: int = 0
    squared_error_sum_masked: float = 0.0
    num_elements_masked: float = 0.0
    squared_error_sum_clamped: float = 0.0
    outlier_count: float = 0.0
    valid_count: int = 0
    fail_count: int = 0
    total_count: int = 0
    legacy_score_sum: float = 0.0
    legacy_num_pots: int = 0
    extra: dict = field(default_factory=dict)

    def add_components(self, comp: dict[str, float]) -> None:
        self.squared_error_sum += comp["raw_sq"]
        self.num_elements += int(comp["raw_n"])
        self.squared_error_sum_masked += comp["masked_sq"]
        self.num_elements_masked += comp["masked_n"]
        self.squared_error_sum_clamped += comp["clamped_sq"]
        self.outlier_count += comp["outlier_count"]

    def add_legacy_euclidean(self, pred: np.ndarray, gt: np.ndarray) -> None:
        diff = np.asarray(pred, dtype=np.float32) - np.asarray(gt, dtype=np.float32)
        self.legacy_score_sum += float(np.sqrt(np.sum(diff**2)))
        self.legacy_num_pots += int(diff.size)

    def metrics_dict(self, prefix: str = "") -> dict[str, float]:
        """Compute mean metrics; keys optionally prefixed with ``eval/{prefix}_``."""
        p = f"{prefix}_" if prefix else ""

        def _mean(sq: float, n: float) -> float:
            return sq / n if n > 0 else float("nan")

        fail_rate = self.fail_count / self.total_count if self.total_count > 0 else float("nan")
        outlier_ratio = (
            self.outlier_count / self.num_elements_masked if self.num_elements_masked > 0 else float("nan")
        )

        out = {
            f"{p}valid_count": float(self.valid_count),
            f"{p}decode_fail_count": float(self.fail_count),
            f"{p}decode_fail_rate": fail_rate,
            f"{p}total_count": float(self.total_count),
            f"{p}sample_mse": _mean(self.squared_error_sum, self.num_elements),
            f"{p}sample_mse_masked": _mean(self.squared_error_sum_masked, self.num_elements_masked),
            f"{p}sample_mse_clamped": _mean(self.squared_error_sum_clamped, self.num_elements_masked),
            f"{p}outlier_ratio": outlier_ratio,
        }
        if self.legacy_num_pots > 0:
            out[f"{p}mse_score"] = self.legacy_score_sum / self.legacy_num_pots
        return out

    def to_stats_dict(self) -> dict[str, Any]:
        """Flat dict for train_ all_reduce (legacy field names preserved)."""
        return {
            "squared_error_sum": self.squared_error_sum,
            "num_elements": self.num_elements,
            "squared_error_sum_masked": self.squared_error_sum_masked,
            "num_elements_masked": self.num_elements_masked,
            "squared_error_sum_clamped": self.squared_error_sum_clamped,
            "outlier_count": self.outlier_count,
            "valid_count": self.valid_count,
            "fail_count": self.fail_count,
            "total_count": self.total_count,
            "legacy_score_sum": self.legacy_score_sum,
            "legacy_num_pots": self.legacy_num_pots,
            **self.extra,
        }

    @classmethod
    def from_stats_dict(cls, stats: dict[str, Any]) -> ActionMseAccumulator:
        known = {
            "squared_error_sum",
            "num_elements",
            "squared_error_sum_masked",
            "num_elements_masked",
            "squared_error_sum_clamped",
            "outlier_count",
            "valid_count",
            "fail_count",
            "total_count",
            "legacy_score_sum",
            "legacy_num_pots",
        }
        extra = {k: v for k, v in stats.items() if k not in known}
        return cls(
            squared_error_sum=float(stats.get("squared_error_sum", 0.0)),
            num_elements=int(stats.get("num_elements", 0)),
            squared_error_sum_masked=float(stats.get("squared_error_sum_masked", 0.0)),
            num_elements_masked=float(stats.get("num_elements_masked", 0.0)),
            squared_error_sum_clamped=float(stats.get("squared_error_sum_clamped", 0.0)),
            outlier_count=float(stats.get("outlier_count", 0.0)),
            valid_count=int(stats.get("valid_count", 0)),
            fail_count=int(stats.get("fail_count", 0)),
            total_count=int(stats.get("total_count", 0)),
            legacy_score_sum=float(stats.get("legacy_score_sum", 0.0)),
            legacy_num_pots=int(stats.get("legacy_num_pots", 0)),
            extra=extra,
        )


def parse_predict_action_output(output_dict: dict) -> np.ndarray:
    pred = output_dict.get("normalized_actions")
    if pred is None:
        raise ValueError("predict_action returned None normalized_actions")
    if isinstance(pred, list):
        if len(pred) == 0 or pred[0] is None:
            raise ValueError("predict_action returned empty/None list")
        pred = pred[0]
    pred = np.asarray(pred)
    if pred.ndim == 3:
        pred = pred[0]
    return pred


def accumulate_sample_mse(
    sample: dict,
    acc: ActionMseAccumulator,
    predict_fn,
    *,
    clamp_max_diff: float = NORM_CLAMP_MAX_DIFF,
    log_failure=None,
) -> ActionMseAccumulator:
    """Run ``predict_fn([sample])`` and update accumulator (per-sample isolation)."""
    acc.total_count += 1
    try:
        output_dict = predict_fn(examples=[sample])
        pred = parse_predict_action_output(output_dict)
        gt = sample["action"]
        mask = sample.get("action_mask")
        comp = compute_action_mse_components(
            pred, gt, action_mask=mask, clamp_max_diff=clamp_max_diff
        )
        acc.add_components(comp)
        acc.valid_count += 1
    except Exception as exc:  # noqa: BLE001
        acc.fail_count += 1
        if log_failure is not None:
            log_failure(exc)
    return acc
