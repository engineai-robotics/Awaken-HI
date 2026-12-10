"""Post-training objectives, selected by ``trainer.algorithm``.

The trainer owns the loop: accumulation windows, optimizer steps, gradient
monitoring, evaluation and checkpointing. An algorithm owns only what is
specific to one objective -- how a microbatch becomes the scalar that gets
backpropagated, and which scalars from that forward pass are worth logging.
A further objective (offline RL, online RL, recap) is therefore a new
:class:`PostTrainAlgorithm` rather than another branch inside
``VLATrainer._train_step``.

``trainer.algorithm`` is optional and defaults to ``flow_matching_sft``, the
objective every existing run was trained with.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

ALGORITHM_KEY = "algorithm"


@dataclass(frozen=True)
class LossOutputs:
    """One forward pass over a training microbatch.

    ``total_loss`` is backpropagated, ``action_loss`` is the headline action
    objective reported as ``action_dit_loss``, and ``outputs`` is the raw
    model output so an algorithm can surface its own extra scalars.
    """

    total_loss: torch.Tensor
    action_loss: torch.Tensor
    outputs: Mapping[str, Any]


class PostTrainAlgorithm(ABC):
    """A single post-training objective, constructed from the run config."""

    name: ClassVar[str] = ""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg

    @abstractmethod
    def compute_loss(self, model, batch) -> LossOutputs:
        """Run one microbatch forward and report the scalars it produced."""

    def diagnostic_metrics(self, losses: LossOutputs) -> dict[str, float]:
        """``debug/*`` scalars, also reported for a microbatch that was skipped."""
        return {
            key: value
            for key, value in losses.outputs.items()
            if key.startswith("debug/") and isinstance(value, (int, float))
        }

    def loss_metrics(self, losses: LossOutputs) -> dict[str, float]:
        """Every loss-derived scalar for a microbatch that reached the optimizer."""
        metrics = self.diagnostic_metrics(losses)
        outputs = losses.outputs
        if "bridge_loss" in outputs:
            metrics["bridge_loss"] = outputs["bridge_loss"].item()
        if "loss" in outputs and outputs["loss"] is not losses.action_loss:
            metrics["total_loss"] = outputs["loss"].item()
        for key, value in outputs.items():
            if key.startswith("ce_loss_layer"):
                metrics[key] = value.item()
        return metrics


class FlowMatchingSFT(PostTrainAlgorithm):
    """Supervised flow-matching regression against logged action chunks."""

    name = "flow_matching_sft"

    def compute_loss(self, model, batch) -> LossOutputs:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model.forward(batch)
            action_loss = outputs["action_loss"]
            total_loss = outputs.get("loss", action_loss)
        return LossOutputs(total_loss=total_loss, action_loss=action_loss, outputs=outputs)


DEFAULT_ALGORITHM = FlowMatchingSFT.name

ALGORITHMS: dict[str, type[PostTrainAlgorithm]] = {FlowMatchingSFT.name: FlowMatchingSFT}


def register_algorithm(
    algorithm: type[PostTrainAlgorithm], *, name: str | None = None, override: bool = False
) -> None:
    """Register an algorithm under ``name`` (default: its ``name`` attribute)."""
    key = name or getattr(algorithm, "name", "")
    if not key:
        raise ValueError("an algorithm needs a non-empty `name`")
    if key in ALGORITHMS and not override:
        raise ValueError(
            f"algorithm `{key}` is already registered; pass override=True to replace it"
        )
    ALGORITHMS[key] = algorithm


def get_algorithm_class(name: str) -> type[PostTrainAlgorithm]:
    try:
        return ALGORITHMS[name]
    except KeyError:
        raise KeyError(
            f"unknown algorithm `{name}`; registered: {sorted(ALGORITHMS)}"
        ) from None


def algorithm_type(cfg: Any) -> str:
    """Read ``trainer.algorithm``, falling back to the pre-registry default."""
    trainer = getattr(cfg, "trainer", None)
    if trainer is None:
        return DEFAULT_ALGORITHM
    name = trainer.get(ALGORITHM_KEY, None)
    return DEFAULT_ALGORITHM if name is None else str(name)


def build_algorithm(cfg: Any) -> PostTrainAlgorithm:
    """Construct the algorithm selected by ``trainer.algorithm``."""
    return get_algorithm_class(algorithm_type(cfg))(cfg)
