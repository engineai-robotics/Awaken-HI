"""Optimizer update boundaries shared by the fixed-step training loops.

Accelerate's DeepSpeed ``backward`` also calls ``engine.step``. Drive the
engine directly here so a microbatch containing several objectives still
produces one engine step, and count successful updates rather than forwards.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import Optional

import torch


@dataclass(frozen=True)
class StepResult:
    boundary: bool
    updated: bool
    skipped: bool = False
    grad_norm: Optional[torch.Tensor] = None


def is_deepspeed_engine(model):
    return callable(getattr(model, "is_gradient_accumulation_boundary", None)) and callable(
        getattr(model, "backward", None)
    )


def configure_accumulation(accelerator, trainer_config):
    """Apply the trainer's accumulation/clipping recipe before prepare()."""
    num_steps = getattr(trainer_config, "gradient_accumulation_steps", None)
    if num_steps is not None:
        if isinstance(num_steps, bool) or not isinstance(num_steps, Integral) or num_steps < 1:
            raise ValueError("trainer.gradient_accumulation_steps must be a positive integer")
        accelerator.gradient_accumulation_steps = int(num_steps)
    gradient_state = getattr(accelerator, "gradient_state", None)
    if gradient_state is not None:
        gradient_state.plugin_kwargs["sync_with_dataloader"] = False

    plugin = getattr(accelerator, "deepspeed_plugin", None)
    if plugin is None:
        return
    if num_steps is not None:
        plugin.gradient_accumulation_steps = int(num_steps)
        plugin.deepspeed_config["gradient_accumulation_steps"] = int(num_steps)
        # Recompute the global batch from runtime microbatch/world sizes instead
        # of retaining a launch JSON's value for a different accumulation recipe.
        plugin.deepspeed_config["train_batch_size"] = "auto"
    if hasattr(trainer_config, "gradient_clipping"):
        clipping = trainer_config.gradient_clipping
        clipping = 0.0 if clipping is None else float(clipping)
        if not isfinite(clipping) or clipping < 0:
            raise ValueError("trainer.gradient_clipping must be finite and nonnegative or None")
        plugin.gradient_clipping = clipping
        plugin.deepspeed_config["gradient_clipping"] = clipping


@contextmanager
def accumulation_context(accelerator, model):
    """Accumulate complete windows across dataloader/virtual epoch boundaries."""
    if is_deepspeed_engine(model):
        # ZeRO owns accumulation. Accelerate's no_sync is unsupported by ZeRO-2/3.
        yield
        return
    gradient_state = getattr(accelerator, "gradient_state", None)
    if gradient_state is not None:
        # These trainers stop by optimizer steps and wrap their loaders. Flushing
        # at either independent loader's end underweights the last short window.
        gradient_state.plugin_kwargs["sync_with_dataloader"] = False
    with accelerator.accumulate(model):
        yield


def backward_loss(accelerator, model, loss):
    """Backpropagate the combined scalar objective without an implicit step."""
    if is_deepspeed_engine(model):
        model.backward(loss)
    else:
        accelerator.backward(loss)


def optimizer_update(
    accelerator, model, optimizer, scheduler, gradient_clipping=None, before_step=None
):
    """Finish one microbatch and report whether parameters actually updated.

    ``before_step(grad_norm)`` runs at a boundary after ordinary clipping and
    before updating/clearing gradients. DeepSpeed clips inside its own step.
    """
    if is_deepspeed_engine(model):
        engine_scheduler = getattr(model, "lr_scheduler", None)
        if (
            engine_scheduler is not None
            and scheduler is not None
            and scheduler is not engine_scheduler
            and getattr(scheduler, "scheduler", None) is not engine_scheduler
        ):
            raise ValueError("DeepSpeed and the trainer must use the same scheduler")
        boundary = bool(model.is_gradient_accumulation_boundary())
        if boundary and before_step is not None:
            before_step(None)
        model.step()
        applied = getattr(model, "was_step_applied", None)
        if callable(applied):
            updated = boundary and bool(applied())
        else:
            updated = boundary and not bool(getattr(model.optimizer, "overflow", False))
        # An engine-owned scheduler has already advanced inside engine.step().
        if updated and scheduler is not None and getattr(model, "lr_scheduler", None) is None:
            scheduler.step()
        # DeepSpeed calculates this norm during step; reading it in the
        # before_step callback would report the preceding update's cached norm.
        grad_norm = None
        getter = getattr(model, "get_global_grad_norm", None)
        if boundary and callable(getter):
            grad_norm = getter()
        return StepResult(
            boundary=boundary, updated=updated, skipped=boundary and not updated, grad_norm=grad_norm
        )

    boundary = bool(accelerator.sync_gradients)
    if not boundary:
        return StepResult(boundary=False, updated=False)
    grad_norm = None
    if gradient_clipping is not None:
        grad_norm = accelerator.clip_grad_norm_(model.parameters(), gradient_clipping)
    if before_step is not None:
        before_step(grad_norm)
    optimizer.step()
    skipped = bool(getattr(optimizer, "step_was_skipped", False))
    if not skipped and scheduler is not None:
        scheduler.step()
    # Clearing before optimizer.step loses all preceding accumulation passes.
    # Overflow also consumes the window, so its gradients must be cleared.
    optimizer.zero_grad(set_to_none=True)
    return StepResult(boundary=True, updated=not skipped, skipped=skipped, grad_norm=grad_norm)


def skip_microbatch(accelerator, model):
    """Ignore an invalid loss before backward without consuming a finite slot.

    Keep pending finite gradients: public zero_grad cannot clear all ZeRO
    partition accumulators, and discarding a partly filled window would lose
    valid data. DeepSpeed has not advanced yet; Accelerate advanced its counter
    on entry to accumulation_context, so undo that increment.
    """
    if is_deepspeed_engine(model):
        return
    accelerator.step -= 1
    accelerator.sync_gradients = accelerator.step % accelerator.gradient_accumulation_steps == 0
