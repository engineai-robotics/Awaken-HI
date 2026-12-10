"""Optional W&B logging for the trainer.

The backend is injected so importing this module cannot initialize Accelerate,
CUDA, or a W&B run. TensorBoard and local metric files remain independent sinks.
"""

import os


def init_wandb(trainer, *, wandb, logger):
    """Initialize rank-0 W&B, then rendezvous every rank even if init failed.

    Call on every rank after distributed model preparation. SDK/config errors
    disable W&B, while rendezvous errors still propagate as training failures.
    Existing SDK timeout settings and run configuration are preserved.
    """
    trainer._wandb_enabled = False
    trainer._wandb_run_started = False
    try:
        disabled = (
            os.environ.get("WANDB_MODE", "").strip().lower() == "disabled"
            or os.environ.get("WANDB_DISABLED", "").strip().lower()
            in {"1", "true", "yes"}
        )
        if trainer.accelerator.is_main_process and not disabled:
            try:
                run = wandb.init(
                    name=trainer.config.run_id,
                    dir=os.path.join(trainer.config.output_dir, "wandb"),
                    project=trainer.config.wandb_project,
                    entity=trainer.config.wandb_entity,
                    group="vla-train",
                )
                trainer._wandb_run_started = run is not None
                trainer._wandb_enabled = trainer._wandb_run_started
                if run is None:
                    logger.warning("W&B init returned no run; continuing without W&B")
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
    finally:
        # Other ranks must not enter the next training collective while rank 0
        # is still initializing the optional network-backed logger.
        trainer.accelerator.wait_for_everyone()
    return trainer._wandb_enabled


def log_wandb(trainer, metrics, *, wandb, logger, step):
    """Log on rank 0; a backend failure disables every later W&B metric call."""
    if not trainer.accelerator.is_main_process or not getattr(trainer, "_wandb_enabled", False):
        return False
    try:
        wandb.log(metrics, step=step)
    except Exception as exc:
        trainer._wandb_enabled = False
        logger.warning(f"W&B log failed; disabling W&B logging: {exc}")
        return False
    return True


def finish_wandb(trainer, *, wandb, logger):
    """Best-effort cleanup, including a run whose logging failed earlier."""
    if not trainer.accelerator.is_main_process:
        return False
    if not getattr(trainer, "_wandb_run_started", False):
        return False
    trainer._wandb_enabled = False
    trainer._wandb_run_started = False
    try:
        wandb.finish()
    except Exception as exc:
        logger.warning(f"W&B finish failed; continuing training shutdown: {exc}")
        return False
    return True
