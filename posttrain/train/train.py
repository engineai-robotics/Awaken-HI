# Copyright 2025 starVLA community. All rights reserved.
# Modifications Copyright (c) 2026 EngineAI.
#
# Derived from StarVLA and substantially modified and refactored by EngineAI.
# StarVLA-derived portions retain their MIT license and attribution; EngineAI
# modifications are licensed under Apache-2.0. See THIRD_PARTY_NOTICES.md.

"""
Trainer built on native PyTorch + Accelerate, keeping the loop explicit.

Launched with an Accelerate DeepSpeed config (``configs/deepspeed_zero2.yaml``)
it trains with ZeRO-2 and bf16. Launched without one it trains in fp32 with
bf16 autocast.

``POSTTRAIN_PRELOAD_MODULES`` (comma-separated module names) is imported before
anything else, for site-specific runtime patches that must load first.
"""

# Standard Library
import importlib
import os

for _module in filter(None, (m.strip() for m in os.environ.get("POSTTRAIN_PRELOAD_MODULES", "").split(","))):
    importlib.import_module(_module)

import argparse
import json
import re
import time
from pathlib import Path
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

# Local Modules
from posttrain.data.loader import build_dataloader
from posttrain.model.config_compat import upgrade_legacy_keys
from posttrain.model.policy import build_policy
from posttrain.train.algorithms import build_algorithm
from posttrain.train.rtc_manifest import save_training_checkpoint, validate_rtc_training_inputs
from posttrain.train.eval_action_mse import (
    ActionMseAccumulator,
    accumulate_sample_mse,
    align_pred_gt_arrays,
    compute_action_mse_components,
)
from posttrain.train.optimizer_step import (
    accumulation_context,
    backward_loss,
    configure_accumulation,
    is_deepspeed_engine,
    optimizer_update,
    skip_microbatch,
)
from posttrain.train.wandb_logging import finish_wandb, init_wandb, log_wandb
from posttrain.train.config_tracker import AccessTrackedConfig, wrap_config
from posttrain.train.trainer_tools import (
    STEP_CHECKPOINT_RE,
    TrainerUtils,
    build_param_lr_groups,
    normalize_dotlist_args,
)


def should_run_evaluation(step, interval, *, optimizer_step_completed, last_eval_step):
    """Trigger once per successful optimizer step, never on accumulation steps."""
    return (
        optimizer_step_completed
        and interval > 0
        and step > 0
        and step % interval == 0
        and step != last_eval_step
    )

# DeepSpeed is enabled by the launcher config, not forced here.
accelerator = Accelerator()
accelerator.print(accelerator.state)


# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def check_run_directory(cfg, output_dir: Path) -> None:
    """Check the run before the dataloader writes shared normalization statistics."""
    cfg = cfg.unwrap() if isinstance(cfg, AccessTrackedConfig) else cfg
    rtc = OmegaConf.select(cfg, "framework.action_model.rtc.enabled", default=False)
    config_path = output_dir / "config.yaml"
    steps = output_dir / "checkpoints"
    has_final = any((output_dir / "final_model").glob("*"))
    if not config_path.is_file():
        if has_final or any(steps.glob("*")) or (output_dir / "dataset_statistics.json").exists():
            raise ValueError(f"Missing run config in {output_dir}. Choose a new RUN_ID.")
        if rtc and cfg.trainer.is_resume:
            raise ValueError(f"No RTC run in {output_dir}. Set RUN_ID to the interrupted run.")
        return

    saved = OmegaConf.load(config_path)
    if rtc != OmegaConf.select(saved, "framework.action_model.rtc.enabled", default=False):
        raise ValueError(f"SFT and RTC cannot share {output_dir}. Choose a new RUN_ID.")
    if not rtc:
        return
    if has_final:
        raise ValueError(f"Completed RTC run in {output_dir}. Choose a new RUN_ID.")
    if not cfg.trainer.is_resume:
        raise ValueError(f"Existing RTC run in {output_dir}. Choose a new RUN_ID or set --trainer.is_resume true.")
    if not any(STEP_CHECKPOINT_RE.fullmatch(p.name) and p.is_file() for p in steps.glob("steps_*")):
        raise ValueError(f"No RTC checkpoint in {steps}. Check RUN_ID.")
    for key, default in (("framework.action_model.rtc.max_prefix_length", 10), ("rtc_contract", None)):
        if OmegaConf.select(cfg, key, default=default) != OmegaConf.select(saved, key, default=default):
            raise ValueError(f"Changed {key} in {output_dir}. Choose a new RUN_ID.")


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)
    check_run_directory(cfg, output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)
    if dist.is_initialized():
        # Finish all directory checks before rank zero can publish statistics.
        dist.barrier()

    return output_dir


def _save_required_runtime_config_values(cfg, config_path: Path) -> None:
    """Persist runtime-critical values that may not be access-tracked.

    The run config is saved as an accessed-config subset. Some dataloader
    switches, such as include_state, can be passed by the training shell and
    still be missed by access tracking, but eval/server commands need them.
    """
    source_cfg = cfg.unwrap() if isinstance(cfg, AccessTrackedConfig) else cfg
    saved_cfg = OmegaConf.load(config_path) if config_path.exists() else OmegaConf.create({})

    key_paths = [
        "datasets.vla_data.include_state",
        "datasets.vla_data.image_transforms",
        "datasets.vla_data.train_image_sizes",
        "datasets.vla_data.image_size",
        "datasets.vla_data.sampling_repeat_rules",
        "datasets.vla_data.action_mode",
        "datasets.vla_data.action_chunk_size",
        "framework.qwenvl.min_pixels",
        "framework.qwenvl.max_pixels",
        "framework.action_model.action_horizon",
    ]
    for key_path in key_paths:
        value = OmegaConf.select(source_cfg, key_path, default=None)
        if value is not None:
            OmegaConf.update(saved_cfg, key_path, value, merge=False)

    OmegaConf.save(saved_cfg, config_path)


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    accelerator.wait_for_everyone()
    return vla_train_dataloader


def prepare_eval_data(cfg) -> dict | None:
    """Build eval dataloaders keyed by split name (``train_set`` / ``test_set``)."""
    dataset_py = cfg.datasets.vla_data.get("dataset_py", "")

    if dataset_py == "lerobot_datasets":
        episode_split_policy = getattr(cfg.datasets.vla_data, "episode_split_policy", None)
        if episode_split_policy:
            from omegaconf import OmegaConf
            from posttrain.data.api import collate_fn, get_vla_dataset

            vla_data_cfg = cfg.datasets.vla_data
            eval_bs = getattr(
                cfg.trainer, "eval_per_device_batch_size", vla_data_cfg.per_device_batch_size
            )
            num_workers = vla_data_cfg.get("num_workers", 4)
            result: dict = {}

            if bool(getattr(cfg.trainer, "eval_enable_train_set", False)):
                train_eval_cfg = OmegaConf.merge(
                    vla_data_cfg, OmegaConf.create({"episode_split": "train"})
                )
                train_eval_dataset = get_vla_dataset(train_eval_cfg, mode="test")
                result["train_set"] = DataLoader(
                    train_eval_dataset,
                    batch_size=eval_bs,
                    collate_fn=collate_fn,
                    num_workers=num_workers,
                    shuffle=False,
                    drop_last=False,
                    pin_memory=vla_data_cfg.get("pin_memory", False),
                )

            if bool(getattr(cfg.trainer, "eval_enable_test_set", True)):
                test_eval_cfg = OmegaConf.merge(
                    vla_data_cfg, OmegaConf.create({"episode_split": "test"})
                )
                test_eval_dataset = get_vla_dataset(test_eval_cfg, mode="test")
                result["test_set"] = DataLoader(
                    test_eval_dataset,
                    batch_size=eval_bs,
                    collate_fn=collate_fn,
                    num_workers=num_workers,
                    shuffle=False,
                    drop_last=False,
                    pin_memory=vla_data_cfg.get("pin_memory", False),
                )

            if result:
                parts = [f"{k}={len(v.dataset)} steps" for k, v in result.items()]
                logger.info(f"LeRobot eval dataloaders: {', '.join(parts)}")
                return result
            logger.warning("LeRobot eval: episode_split_policy set but no eval dataloaders built")
            return None

    return None


def _count_params(module, trainable_only=False):
    if module is None:
        return 0
    return sum(
        p.numel()
        for p in module.parameters()
        if (p.requires_grad or not trainable_only)
    )


def _format_params_b(n: int) -> str:
    """Format parameter count in Billion units."""
    return f"{n / 1e9:.3f}B"


def log_model_parameter_statistics(
    model,
    logger=None,
    accelerator=None,
    title="Model Parameter Statistics (Billion)",
):
    def _count_params(module, trainable_only=False):
        if module is None:
            return 0
        return sum(
            p.numel()
            for p in module.parameters()
            if (p.requires_grad or not trainable_only)
        )

    def _format_params_b(n):
        return f"{n / 1e9:.3f}B"

    if accelerator is not None and not accelerator.is_main_process:
        return

    raw_model = model
    if accelerator is not None:
        try:
            raw_model = accelerator.unwrap_model(model)
        except Exception:
            raw_model = model

    total_params = _count_params(raw_model, False)
    trainable_params = _count_params(raw_model, True)

    vlm_module = getattr(raw_model, "qwen_vl_interface", None)
    action_module = getattr(raw_model, "action_model", None)

    vlm_total = _count_params(vlm_module, False)
    vlm_trainable = _count_params(vlm_module, True)

    dit_total = _count_params(action_module, False)
    dit_trainable = _count_params(action_module, True)

    other_total = total_params - vlm_total - dit_total
    other_trainable = trainable_params - vlm_trainable - dit_trainable

    frozen_params = total_params - trainable_params
    trainable_ratio = (
        trainable_params / total_params * 100 if total_params > 0 else 0
    )

    lines = [
        "",
        "=" * 80,
        title,
        "=" * 80,
        f"Total params        : {_format_params_b(total_params)}",
        f"Trainable params    : {_format_params_b(trainable_params)}",
        f"Frozen params       : {_format_params_b(frozen_params)}",
        f"Trainable ratio     : {trainable_ratio:.2f}%",
        "-" * 80,
        f"VLM total params    : {_format_params_b(vlm_total)}",
        f"VLM trainable params: {_format_params_b(vlm_trainable)}",
        "-" * 80,
        f"DiT total params    : {_format_params_b(dit_total)}",
        f"DiT trainable params: {_format_params_b(dit_trainable)}",
        "-" * 80,
        f"Other total params  : {_format_params_b(other_total)}",
        f"Other trainable     : {_format_params_b(other_trainable)}",
        "=" * 80,
        "",
    ]

    msg = "\n".join(lines)

    if logger is not None:
        logger.info(msg)
    else:
        print(msg)


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    rtc_training = False

    # Grad-norm monitoring module registry: metric key -> attribute path on the
    # unwrapped model. Add/remove modules here without touching the train loop.
    # Paths that do not exist on a given framework are skipped safely, so this
    # stays compatible across frameworks (DiT path only resolves for Qwen).
    _GRAD_MONITOR_MODULES = {
        "grad/action_model_norm": "action_model",
        "grad/dit_norm_local_or_reduced": "action_model.model",
        "grad/action_encoder_norm": "action_model.action_encoder",
        "grad/action_decoder_norm": "action_model.action_decoder",
        "grad/state_encoder_norm": "action_model.state_encoder",
    }

    def __init__(
        self,
        cfg,
        model,
        vla_train_dataloader,
        optimizer,
        lr_scheduler,
        accelerator,
        vla_eval_dataloaders=None,
    ):
        self.config = cfg
        self.rtc_training = cfg.framework.action_model.get("rtc", {}).get("enabled", False)
        self.algorithm = build_algorithm(cfg)
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.vla_eval_dataloaders = vla_eval_dataloaders or {}
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        configure_accumulation(self.accelerator, self.config.trainer)

        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()
        self._eval_decode_fail_logged = 0
        self._last_eval_step = None

    def _model_for_inference(self):
        """Unwrap Accelerate/DeepSpeed model for ``predict_action`` (custom methods)."""
        return self.accelerator.unwrap_model(self.model)

    def _maybe_dump_sample_log(self, batch_vla) -> None:
        """Periodically dump raw + processed training samples on rank-0.

        Controlled by ``trainer.sample_log_interval`` (steps; <=0 disables) and
        ``trainer.sample_log_max_samples``. Writes to
        ``<output_dir>/sample_logs/step_XXXXXX/``.
        """
        interval = int(getattr(self.config.trainer, "sample_log_interval", 0) or 0)
        if interval <= 0 or not self.accelerator.is_main_process:
            return
        # Log at step 1 (first real step) and every ``interval`` steps.
        if not (self.completed_steps == 1 or self.completed_steps % interval == 0):
            return

        infer_model = self._model_for_inference()
        if not hasattr(infer_model, "dump_sample_log"):
            return
        try:
            batch_list = [s for s in list(batch_vla) if s is not None]
            if not batch_list:
                return
            max_samples = int(getattr(self.config.trainer, "sample_log_max_samples", 2))
            out_dir = os.path.join(
                self.config.output_dir, "sample_logs", f"step_{self.completed_steps:06d}"
            )
            infer_model.dump_sample_log(batch_list, out_dir, max_samples=max_samples)
            logger.info(f"[SampleLog] dumped sample log -> {out_dir}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[SampleLog] failed at step {self.completed_steps}: {exc}", exc_info=True)

    def _log_eval_decode_failure(self, exc: Exception, *, context: str) -> None:
        """Log eval decode failures on rank-0 (first few with full traceback)."""
        if not self.accelerator.is_main_process:
            return
        self._eval_decode_fail_logged += 1
        if self._eval_decode_fail_logged <= 3:
            logger.warning(
                f"[Eval] {context} failed (step={self.completed_steps}): {exc}",
                exc_info=True,
            )
        elif self._eval_decode_fail_logged == 4:
            logger.warning(
                f"[Eval] further decode failures suppressed (step={self.completed_steps})"
            )

    def prepare_training(self):
        configure_accumulation(self.accelerator, self.config.trainer)
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)

        log_model_parameter_statistics(
            self.model,
            logger=logger,
            accelerator=self.accelerator,
            title="Parameter Statistics After Freezing / Before DeepSpeed Prepare",
        )
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        log_model_parameter_statistics(
            self.model,
            logger=logger,
            accelerator=self.accelerator,
            title="Parameter Statistics After Accelerate/DeepSpeed Prepare",
        )

        self._init_wandb()
        self._init_tensorboard()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize optional W&B and synchronize every rank afterwards."""
        init_wandb(self, wandb=wandb, logger=logger)

    # ------------------------------------------------------------------
    # TensorBoard mirror logging (main-process only, independent of wandb).
    #
    # This is an ADDITIVE, default-on scalar sink: it never modifies the wandb
    # metrics dict, the wandb tags, the logging frequency, or any non-main-rank
    # behaviour. If TensorBoard is unavailable it degrades to a no-op so training
    # is never affected.
    # ------------------------------------------------------------------
    def _init_tensorboard(self):
        """Initialize a rank-0 TensorBoard ``SummaryWriter`` under the run dir."""
        self.tb_writer = None
        self._lr_group_map = {}
        if not self.accelerator.is_main_process:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:  # noqa: BLE001 - never break training on TB import
            logger.warning(f"TensorBoard unavailable; skipping TB logging: {exc}")
            return
        tb_dir = os.path.join(self.config.output_dir, "tensorboard")
        os.makedirs(tb_dir, exist_ok=True)
        try:
            self.tb_writer = SummaryWriter(log_dir=tb_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Failed to create TensorBoard writer; disabling TB: {exc}")
            self.tb_writer = None
            return
        self._build_lr_group_map()
        logger.info(f"📈 TensorBoard logging enabled -> {tb_dir}")

    def _build_lr_group_map(self):
        """Map semantic LR tags to optimizer param-group indices (best effort).

        ``lr_scheduler.get_last_lr()`` returns per-group LRs aligned with
        ``optimizer.param_groups``; each group carries a ``name`` set by
        ``build_param_lr_groups`` (module path, or ``base`` for the remainder).
        We resolve the *actual* group each module trains under:

          * ``lr/vlm``          -> ``qwen_vl_interface`` group
          * ``lr/action_expert``-> ``action_model`` group
        """
        self._lr_group_map = {}
        param_groups = getattr(self.optimizer, "param_groups", None)
        if not param_groups:
            return
        names = [g.get("name") for g in param_groups]

        def _find(name):
            return names.index(name) if name in names else None

        idx = _find("qwen_vl_interface")
        if idx is not None:
            self._lr_group_map["lr/vlm"] = idx
        idx = _find("action_model")
        if idx is not None:
            self._lr_group_map["lr/action_expert"] = idx

    def _tb_lr_metrics(self) -> dict:
        """Current LR scalars for TensorBoard: legacy tag + per-module tags."""
        metrics: dict = {}
        try:
            lrs = self.lr_scheduler.get_last_lr()
        except Exception:  # noqa: BLE001
            return metrics
        if not lrs:
            return metrics
        metrics["learning_rate"] = float(lrs[0])
        for tag, idx in getattr(self, "_lr_group_map", {}).items():
            if idx is not None and idx < len(lrs):
                metrics[tag] = float(lrs[idx])
        return metrics

    def _tb_add_scalar(self, key, value, step) -> None:
        """Write one finite numeric scalar to TensorBoard (no-op if disabled)."""
        writer = getattr(self, "tb_writer", None)
        if writer is None:
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        v = float(value)
        if not np.isfinite(v):
            return
        writer.add_scalar(key, v, step)

    def _tb_log_train(self, metrics: dict) -> None:
        """Mirror the confirmed core train/timing/LR scalars to TensorBoard."""
        if getattr(self, "tb_writer", None) is None:
            return
        step = self.completed_steps
        for key in ("action_dit_loss", "total_loss", "data_time", "model_time"):
            if key in metrics:
                self._tb_add_scalar(key, metrics[key], step)
        for key, value in metrics.items():
            if key.startswith("debug/rtc_"):
                self._tb_add_scalar(key, value, step)
        # actual applied LRs (vlm / action expert).
        for tag, value in self._tb_lr_metrics().items():
            self._tb_add_scalar(tag, value, step)

    def _tb_log_eval(self, eval_metrics: dict) -> None:
        """Mirror legacy eval scalars and the optional full-validation metrics."""
        if getattr(self, "tb_writer", None) is None:
            return
        step = self.completed_steps
        for key, value in eval_metrics.items():
            if (
                key.endswith("sample_mse")
                or key.endswith("sample_mse_clamped")
                or key.endswith("outlier_ratio")
            ):
                self._tb_add_scalar(key, value, step)

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        checkpoint_source = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = checkpoint_source

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_checkpoint_weights(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if checkpoint_source:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_checkpoint_weights(self.model, checkpoint_source, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = checkpoint_source
            logger.info(f"Loaded checkpoint: {checkpoint_source}, steps: {self.completed_steps}")
        else:
            logger.info("No checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _write_model_weights(self, state_dict, directory, prefix):
        save_format = getattr(self.config.trainer, "save_format", "pt")
        if save_format not in ("safetensors", "pt"):
            raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
        filename = prefix + ("model.safetensors" if save_format == "safetensors" else "pytorch_model.pt")
        path = Path(directory) / filename
        if self.rtc_training:
            save_training_checkpoint(
                state_dict, path, config=self.config, model=self.accelerator.unwrap_model(self.model),
                normalization=Path(self.config.output_dir) / "dataset_statistics.json",
            )
        elif save_format == "safetensors":
            from safetensors.torch import save_file
            save_file(state_dict, str(path))
        else:
            torch.save(state_dict, path)
        return path

    def _save_accessed_config(self):
        if self.rtc_training:
            # The RTC writer has already published the complete, resolved run config.
            return
        if isinstance(self.config, AccessTrackedConfig):
            logger.info("📊 Saving accessed configuration...")
            output_dir = Path(self.config.output_dir)
            config_path = output_dir / "config.yaml"
            self.config.save_accessed_config(config_path, use_original_values=False)
            _save_required_runtime_config_values(self.config, config_path)
            logger.info("✅ Configuration files saved")

    def _save_checkpoint(self):
        """Save current training state."""
        # ZeRO-3 state gathering requires every rank to participate.
        state_dict = self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            checkpoint_path = self._write_model_weights(
                state_dict, self.checkpoint_dir, f"steps_{self.completed_steps}_"
            )

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            self._save_accessed_config()

        self.accelerator.wait_for_everyone()

    def _maybe_add_debug_train_state(self, step_metrics: dict) -> None:
        """Inject epoch-boundary / model-mode debug signals into logged metrics.

        Gated by ``trainer.debug_train_state``. Helps confirm whether the
        synchronized step-5200 loss jump aligns with a virtual-epoch wrap
        (``vla_epoch_count`` increment) and whether the model is left in eval
        mode after an eval/sample-log/save event.
        """
        if not bool(getattr(self.config.trainer, "debug_train_state", False)):
            return
        try:
            steps_per_epoch = max(len(self.vla_train_dataloader), 1)
        except TypeError:
            steps_per_epoch = 1
        step_metrics["debug/epoch_float"] = self.completed_steps / steps_per_epoch
        step_metrics["debug/vla_epoch_count"] = float(getattr(self, "vla_epoch_count", 0))
        step_metrics["debug/model_training"] = 1.0 if self.model.training else 0.0

    # ------------------------------------------------------------------
    # Grad / parameter monitoring (config-gated, default on).
    #
    # All computation lives in these helpers so ``_train_step`` only calls them
    # at the backward / clip / step boundaries and merges the returned metrics.
    # Helpers are read-only (never touch grads / params / optimizer state) and
    # degrade to an empty dict whenever a module or gradient is unavailable.
    # ------------------------------------------------------------------
    def _grad_monitor_enabled(self) -> bool:
        """Master switch for grad-norm monitoring (default on)."""
        return bool(getattr(self.config.trainer, "monitor_grad_norm", True))

    def _should_monitor_grad_modules(self) -> bool:
        """Whether to run the heavier per-module / finite scans this step.

        Frequency-gated to align with the step that ``_log_metrics`` will emit
        (``completed_steps`` is incremented after ``_train_step`` returns).
        """
        if not bool(getattr(self.config.trainer, "monitor_grad_norm_modules", True)):
            return False
        freq = getattr(self.config.trainer, "monitor_grad_norm_frequency", None)
        if freq is None:
            freq = getattr(self.config.trainer, "logging_frequency", 50)
        freq = max(int(freq), 1)
        return (self.completed_steps + 1) % freq == 0

    @staticmethod
    def _resolve_module(root, path: str):
        """Resolve a dotted attribute path to a submodule, or None if missing."""
        module = root
        for attr in path.split("."):
            module = getattr(module, attr, None)
            if module is None:
                return None
        return module

    @staticmethod
    def _module_grad_sq(module, device) -> torch.Tensor:
        """Local sum-of-squares of a module's gradients (fp64 device scalar).

        Non-finite grad entries are zeroed before squaring so a single NaN does
        not swallow the whole norm; finiteness is tracked separately.
        """
        sq = torch.zeros((), device=device, dtype=torch.float64)
        for p in module.parameters():
            g = p.grad
            if g is None:
                continue
            gd = torch.nan_to_num(g.detach().double(), nan=0.0, posinf=0.0, neginf=0.0)
            sq = sq + gd.pow(2).sum()
        return sq

    def _global_grad_norm_value(self, clip_return):
        """Authoritative pre-clip global grad norm.

        Prefers the supplied norm from ordinary clipping or DeepSpeed's
        completed step; falls back to the engine's cached global gradient norm.
        """
        if clip_return is not None:
            try:
                return float(clip_return)
            except (TypeError, ValueError):
                pass
        getter = getattr(self.model, "get_global_grad_norm", None)
        if callable(getter):
            try:
                val = getter()
                if val is not None:
                    return float(val)
            except Exception:  # noqa: BLE001 - diagnostics must never break training
                pass
        return None

    def _grad_metrics_after_backward(self, clip_return, *, collect_module_metrics=True) -> dict:
        """Collect global norms and optionally inspect pending module gradients."""
        if not self._grad_monitor_enabled():
            return {}

        metrics: dict = {}
        global_norm = self._global_grad_norm_value(clip_return)
        if global_norm is not None:
            finite = bool(np.isfinite(global_norm))
            metrics["grad/global_norm_before_clip"] = global_norm
            metrics["grad/isfinite"] = 1.0 if finite else 0.0
            clip_thr = self.config.trainer.gradient_clipping
            if clip_thr is not None:
                clip_thr = float(clip_thr)
                metrics["grad/clip_triggered"] = 1.0 if (finite and global_norm > clip_thr) else 0.0
                metrics["grad/global_norm_after_clip_est"] = (
                    min(global_norm, clip_thr) if finite else global_norm
                )

        if collect_module_metrics and self._should_monitor_grad_modules():
            metrics.update(self._grad_module_metrics())
        return metrics

    def _grad_module_metrics(self) -> dict:
        """Best-effort per-module grad norms + whole-model non-finite grad scan.

        Module norms are diagnostic only: under DeepSpeed ZeRO-2 gradients are
        partitioned, so per-rank sum-of-squares are all-reduced (SUM) to recover
        the global value where possible. When grads are held outside ``.grad``
        the norms fall back to 0 and ``grad/global_norm_before_clip`` remains the
        authoritative signal.
        """
        unwrapped = self.accelerator.unwrap_model(self.model)
        device = self.accelerator.device

        keys: list = []
        sq_tensors: list = []
        for key, path in self._GRAD_MONITOR_MODULES.items():
            module = self._resolve_module(unwrapped, path)
            if module is None:
                continue
            keys.append(key)
            sq_tensors.append(self._module_grad_sq(module, device))

        nonfinite_elems = torch.zeros((), device=device, dtype=torch.float64)
        total_elems = torch.zeros((), device=device, dtype=torch.float64)
        nonfinite_tensors = torch.zeros((), device=device, dtype=torch.float64)
        for p in unwrapped.parameters():
            g = p.grad
            if g is None:
                continue
            gd = g.detach()
            nf = (~torch.isfinite(gd)).sum().double()
            nonfinite_elems = nonfinite_elems + nf
            total_elems = total_elems + float(gd.numel())
            nonfinite_tensors = nonfinite_tensors + (nf > 0).double()

        packed = torch.stack(sq_tensors + [nonfinite_elems, total_elems, nonfinite_tensors])
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)

        metrics: dict = {}
        n_mod = len(sq_tensors)
        for i, key in enumerate(keys):
            metrics[key] = float(packed[i].clamp_min(0).sqrt().item())
        nf_elems = float(packed[n_mod].item())
        tot_elems = float(packed[n_mod + 1].item())
        nf_tensors = float(packed[n_mod + 2].item())
        metrics["grad/nonfinite_param_count"] = nf_tensors
        metrics["grad/nonfinite_elem_ratio"] = (nf_elems / tot_elems) if tot_elems > 0 else 0.0
        return metrics

    def _param_metrics_after_step(self) -> dict:
        """Check that ``action_model`` params stayed finite after optimizer step.

        Detects parameter corruption from a bad update even when the loss/grad
        looked finite. Limited to ``action_model`` to avoid scanning the frozen
        VLM; ZeRO-2 keeps full params on every rank so this is a valid check.
        """
        if not self._grad_monitor_enabled():
            return {}
        if not bool(getattr(self.config.trainer, "monitor_param_finite_after_step", True)):
            return {}
        if not self._should_monitor_grad_modules():
            return {}

        unwrapped = self.accelerator.unwrap_model(self.model)
        action_model = self._resolve_module(unwrapped, "action_model")
        if action_model is None:
            return {}

        device = self.accelerator.device
        nonfinite = torch.zeros((), device=device, dtype=torch.float64)
        for p in action_model.parameters():
            nonfinite = nonfinite + (~torch.isfinite(p.detach())).sum().double()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(nonfinite, op=dist.ReduceOp.SUM)
        return {
            "param/action_model_isfinite_after_step": 1.0 if nonfinite.item() == 0 else 0.0
        }

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and self.accelerator.is_main_process:
            metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]
            metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
            metrics.update(self._get_sampling_wandb_metrics())
            metrics.update(getattr(self, "_gbs_wandb_metrics", {}))
            log_wandb(self, metrics, wandb=wandb, logger=logger, step=self.completed_steps)
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")
            self._tb_log_train(metrics)

    def _create_data_iterators(self):
        """Create data iterators for training and eval dataloaders.

        Only the real training iterator and dedicated eval iterators are created
        eagerly. The train-set fallback iterator (``vla_eval_train_iter``) is left
        as ``None`` and created lazily on first use in ``_get_next_eval_train_batch``,
        so that when dedicated eval dataloaders exist (``eval_enable_test_set``
        + ``episode_split_policy``) we do not spin up a second set of DataLoader
        workers / prefetch on the same train dataloader.
        """
        self.vla_iter = iter(self.vla_train_dataloader)
        self.vla_eval_train_iter = None
        self.vla_eval_iters = {}
        for key, dl in self.vla_eval_dataloaders.items():
            self.vla_eval_iters[key] = iter(dl)

    def _get_next_eval_train_batch(self):
        """Fetch eval batches without advancing the training iterator.

        Lazily (re)creates the train-set fallback iterator; this path only runs
        when there are no dedicated eval dataloaders.
        """
        if self.vla_eval_train_iter is None:
            from posttrain.data.image_transforms import make_image_eval_dataloader

            self._fallback_eval_loader = make_image_eval_dataloader(self.vla_train_dataloader)
            self.vla_eval_train_iter = iter(self._fallback_eval_loader)
        try:
            return next(self.vla_eval_train_iter)
        except StopIteration:
            self.vla_eval_train_iter = iter(self._fallback_eval_loader)
            return next(self.vla_eval_train_iter)

    def _get_next_batch(self):
        """Get next training batch (automatically handles epoch wrap-around)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        self._update_sampling_stats(batch_vla)
        return batch_vla

    def _update_sampling_stats(self, batch):
        """Maintain a fixed-size ring buffer of debug info for sampling stats.

        Only active when ``datasets.vla_data.debug_sampling`` is True.
        Buffer size is 4096; we only track on rank-0 to avoid cross-rank overhead.
        """
        debug_cfg = self.config.datasets.get("vla_data", {})
        if not getattr(debug_cfg, "debug_sampling", False):
            return
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        import collections, math

        if not hasattr(self, "_sampling_ring"):
            self._sampling_ring = collections.deque(maxlen=4096)
            self._sampling_pivot_bins = np.zeros(20, dtype=np.int64)
            self._sampling_seen_files: set = set()

        for sample in batch:
            if sample is None or "debug" not in sample:
                continue
            dbg = sample["debug"]
            if "embodiment_id" in dbg:
                eid = int(dbg["embodiment_id"])
                if not hasattr(self, "_embodiment_counts"):
                    import collections

                    self._embodiment_counts = collections.Counter()
                self._embodiment_counts[eid] += 1
                continue
            if "hdf5" not in dbg:
                continue
            self._sampling_ring.append(dbg["hdf5"])
            self._sampling_seen_files.add(dbg["hdf5"])
            bin_idx = min(int(float(dbg.get("pivot_norm", 0)) * 20), 19)
            self._sampling_pivot_bins[bin_idx] += 1

    def _get_sampling_wandb_metrics(self) -> dict:
        """Compute sampling summary metrics from the ring buffer for wandb."""
        import collections, math
        if hasattr(self, "_embodiment_counts") and self._embodiment_counts:
            total = sum(self._embodiment_counts.values())
            metrics = {}
            for eid, count in self._embodiment_counts.items():
                metrics[f"sample/embodiment_{eid}_ratio"] = count / max(total, 1)
            metrics["sample/embodiment_unique"] = len(self._embodiment_counts)
            return metrics
        if not hasattr(self, "_sampling_ring") or not self._sampling_ring:
            return {}
        ring = list(self._sampling_ring)
        task_counter = collections.Counter(ring)
        unique_window = len(set(ring))
        top_ratio = task_counter.most_common(1)[0][1] / max(len(ring), 1)
        counts = self._sampling_pivot_bins.astype(float)
        total = max(counts.sum(), 1)
        probs = counts / total
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log(probs))
        max_entropy = math.log(20)
        return {
            "sample/unique_files_window": unique_window,
            "sample/top_file_ratio_window": top_ratio,
            "sample/pivot_mean": float(np.average(
                np.linspace(0.025, 0.975, 20), weights=self._sampling_pivot_bins + 1e-9
            )),
            "sample/pivot_entropy": entropy / max_entropy if max_entropy > 0 else 0.0,
            "sample/total_unique_files_seen": len(self._sampling_seen_files),
        }

    def _sampling_log_dir(self) -> str:
        return os.path.join(self.config.output_dir, "sampling_logs")

    def _dataset_total_steps(self) -> int:
        """Total step count across the mixture, for cumulative unique ratio."""
        if hasattr(self, "_cached_total_steps"):
            return self._cached_total_steps
        total = 0
        ds = getattr(self.vla_train_dataloader, "dataset", None)
        datasets = getattr(ds, "datasets", None)
        if datasets:
            for d in datasets:
                try:
                    total += len(d.all_steps)
                except Exception:  # noqa: BLE001
                    pass
        self._cached_total_steps = total
        return total

    def _maybe_log_gbs_sampling(self, batch_vla) -> None:
        """Config-gated GBS sampling audit.

        Enabled via ``trainer.debug_sampling_log``. Extracts ``_sampling_meta`` from
        the batch, optionally gathers across ranks (``trainer.sampling_log_all_gather``,
        default True) to reflect the true global batch, then rank-0 accumulates a
        cumulative unique set, exposes per-GBS wandb metrics, and periodically writes
        ``sampling_logs/*.jsonl`` + ``summary.csv`` every ``trainer.sampling_log_interval``.
        """
        if not bool(getattr(self.config.trainer, "debug_sampling_log", False)):
            return

        local_meta = []
        for sample in batch_vla:
            if not isinstance(sample, dict):
                continue
            meta = sample.get("_sampling_meta")
            if meta is not None:
                local_meta.append(meta)

        gathered = local_meta
        all_gather = bool(getattr(self.config.trainer, "sampling_log_all_gather", True))
        if (
            all_gather
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            world_size = dist.get_world_size()
            buf = [None for _ in range(world_size)]
            dist.all_gather_object(buf, local_meta)
            gathered = [m for part in buf for m in (part or [])]

        # Only rank-0 aggregates and writes (collective above already done by all ranks).
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        self._accumulate_gbs_sampling(gathered)

    def _accumulate_gbs_sampling(self, metas: list) -> None:
        """Rank-0 accumulation + periodic flush for GBS sampling audit."""
        if not hasattr(self, "_gbs_unique_uids"):
            self._gbs_unique_uids: set = set()
            os.makedirs(self._sampling_log_dir(), exist_ok=True)

        uids = [(m.get("dataset_index", -1), m.get("single_step_index", -1)) for m in metas]
        total = len(uids)
        unique_this = len(set(uids))
        dup_factor = (total / unique_this) if unique_this else 0.0
        self._gbs_unique_uids.update(uids)

        total_steps = self._dataset_total_steps()
        cum_ratio = (len(self._gbs_unique_uids) / total_steps) if total_steps else 0.0

        self._gbs_wandb_metrics = {
            "debug/gbs_total": float(total),
            "debug/gbs_unique_step_uid": float(unique_this),
            "debug/gbs_duplicate_factor": float(dup_factor),
            "debug/cumulative_unique_ratio": float(cum_ratio),
        }

        interval = int(getattr(self.config.trainer, "sampling_log_interval", 1000) or 1000)
        if interval > 0 and self.completed_steps % interval == 0:
            self._flush_gbs_sampling(metas, total, unique_this, dup_factor, cum_ratio, interval)

    def _flush_gbs_sampling(
        self, metas, total, unique_this, dup_factor, cum_ratio, interval
    ) -> None:
        """Write per-record jsonl snapshot + append a summary.csv row (rank-0)."""
        out_dir = self._sampling_log_dir()
        bucket = ((self.completed_steps - 1) // interval) * interval
        jsonl_path = os.path.join(
            out_dir, f"step_{bucket:06d}_step_{bucket + interval:06d}.jsonl"
        )
        try:
            with open(jsonl_path, "a") as f:
                for m in metas:
                    rec = dict(m)
                    rec["global_step"] = int(self.completed_steps)
                    f.write(json.dumps(rec) + "\n")
        except OSError as exc:
            logger.warning(f"[GBSSampling] failed to write {jsonl_path}: {exc}")

        summary_path = os.path.join(out_dir, "summary.csv")
        try:
            new_file = not os.path.exists(summary_path)
            with open(summary_path, "a") as f:
                if new_file:
                    f.write("step,total,unique,dup_factor,cumulative_unique_ratio\n")
                f.write(
                    f"{self.completed_steps},{total},{unique_this},"
                    f"{dup_factor:.4f},{cum_ratio:.6f}\n"
                )
        except OSError as exc:
            logger.warning(f"[GBSSampling] failed to write {summary_path}: {exc}")

        logger.info(
            f"[GBSSampling] step={self.completed_steps} total={total} "
            f"unique={unique_this} dup_factor={dup_factor:.3f} "
            f"cumulative_unique_ratio={cum_ratio:.6f}"
        )

    def _get_next_eval_batch(self, split_key: str):
        """Get next eval batch; wraps around the eval dataloader automatically."""
        try:
            return next(self.vla_eval_iters[split_key])
        except StopIteration:
            self.vla_eval_iters[split_key] = iter(self.vla_eval_dataloaders[split_key])
            return next(self.vla_eval_iters[split_key])

    def train(self):
        """Execute training with schedules tied to successful optimizer updates."""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            optimizer_step_completed = bool(step_metrics["train/optimizer_step_completed"])
            if optimizer_step_completed:
                progress_bar.update(1)
                self.completed_steps += 1
                self._maybe_dump_sample_log(batch_vla)
                self._maybe_log_gbs_sampling(batch_vla)

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if should_run_evaluation(
                self.completed_steps,
                self.config.trainer.eval_interval,
                optimizer_step_completed=optimizer_step_completed,
                last_eval_step=self._last_eval_step,
            ):
                step_metrics = self.eval_action_model(step_metrics)
                self._last_eval_step = self.completed_steps

            if optimizer_step_completed:
                step_metrics["data_time"] = t_end_data - t_start_data
                step_metrics["model_time"] = t_end_model - t_start_model
                self._maybe_add_debug_train_state(step_metrics)
                self._log_metrics(step_metrics)

            if (
                optimizer_step_completed
                and self.completed_steps % self.config.trainer.save_interval == 0
                and self.completed_steps > 0
            ):
                self._save_checkpoint()

        progress_bar.close()
        self._finalize_training()

    @staticmethod
    def _align_pred_gt_arrays(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        return align_pred_gt_arrays(pred, gt)

    def _accumulate_sample_mse(
        self,
        sample: dict,
        acc: ActionMseAccumulator,
    ) -> ActionMseAccumulator:
        """Run predict_action on one sample and accumulate MSE stats."""
        infer_model = self._model_for_inference()

        def _log(exc: Exception) -> None:
            self._log_eval_decode_failure(exc, context="per-sample predict_action")

        return accumulate_sample_mse(
            sample,
            acc,
            infer_model.predict_action,
            log_failure=_log,
        )

    def _eval_train_sample_batches(self, eval_num_batches: int) -> dict:
        """Legacy eval: sample ``eval_num_batches`` from the train dataloader."""
        acc = ActionMseAccumulator()
        self._eval_decode_fail_logged = 0

        infer_model = self._model_for_inference()
        self.model.eval()
        try:
            with torch.no_grad():
                for _ in range(eval_num_batches):
                    batch = self._get_next_eval_train_batch()
                    batch_list = list(batch)

                    batch_ok = False
                    try:
                        output_dict = infer_model.predict_action(examples=batch_list)
                        normalized_actions = output_dict.get("normalized_actions")
                        if normalized_actions is None:
                            raise ValueError("predict_action returned None normalized_actions")
                        actions = np.array([example["action"] for example in batch_list])
                        masks = [
                            example.get("action_mask") for example in batch_list
                        ]
                        preds = np.array(normalized_actions)
                        if preds.ndim == 2:
                            preds = preds[:, np.newaxis, :]
                        if actions.ndim == 2:
                            actions = actions[:, np.newaxis, :]
                        min_b = min(preds.shape[0], actions.shape[0])
                        min_t = min(preds.shape[1], actions.shape[1])
                        preds = preds[:min_b, :min_t].astype(np.float32)
                        actions = actions[:min_b, :min_t].astype(np.float32)
                        acc.total_count += len(batch_list)
                        for i in range(min_b):
                            mask_i = masks[i] if i < len(masks) else None
                            comp = compute_action_mse_components(
                                preds[i], actions[i], action_mask=mask_i
                            )
                            acc.add_components(comp)
                            acc.add_legacy_euclidean(preds[i], actions[i])
                        acc.valid_count += min_b
                        batch_ok = True
                    except Exception as exc:  # noqa: BLE001
                        self._log_eval_decode_failure(
                            exc,
                            context="batch predict_action (falling back to per-sample)",
                        )

                    if not batch_ok:
                        for sample in batch_list:
                            self._accumulate_sample_mse(sample, acc)
        finally:
            # Always restore train mode; an exception mid-eval must not leak
            # eval mode into subsequent training steps (sustained loss regime shift).
            self.model.train()
        stats = acc.to_stats_dict()
        stats["mode"] = "train_sample"
        return stats

    def _eval_split_batches(self, split_key: str, eval_num_batches: int) -> dict:
        """Evaluate on a dedicated eval dataloader with per-sample decode isolation."""
        acc = ActionMseAccumulator()
        self._eval_decode_fail_logged = 0

        self.model.eval()
        try:
            with torch.no_grad():
                for _ in range(eval_num_batches):
                    batch = self._get_next_eval_batch(split_key)
                    for sample in batch:
                        self._accumulate_sample_mse(sample, acc)
        finally:
            # Always restore train mode even if per-sample eval raises.
            self.model.train()
        stats = acc.to_stats_dict()
        stats["split_key"] = split_key
        return stats

    def _all_reduce_eval_stats(self, stats: dict) -> dict:
        """All-reduce scalar eval counters across distributed ranks."""
        device = self.accelerator.device
        keys = [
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
        ]
        reduced = {}
        for key in keys:
            t = torch.tensor(float(stats.get(key, 0.0)), device=device)
            if dist.is_initialized():
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
            reduced[key] = t.item()
        return reduced

    def _format_eval_log(
        self,
        prefix: str,
        reduced: dict,
        *,
        legacy: bool = False,
    ) -> tuple[dict, str]:
        acc = ActionMseAccumulator.from_stats_dict(reduced)
        fail_rate = acc.fail_count / acc.total_count if acc.total_count > 0 else float("nan")

        def _mean(sq: float, n: float) -> float:
            return sq / n if n > 0 else float("nan")

        mse = _mean(acc.squared_error_sum, acc.num_elements)
        mse_m = _mean(acc.squared_error_sum_masked, acc.num_elements_masked)
        mse_c = _mean(acc.squared_error_sum_clamped, acc.num_elements_masked)
        outlier_ratio = (
            acc.outlier_count / acc.num_elements_masked if acc.num_elements_masked > 0 else float("nan")
        )

        if legacy:
            metrics = {
                "eval/valid_count": acc.valid_count,
                "eval/decode_fail_count": acc.fail_count,
                "eval/decode_fail_rate": fail_rate,
                "eval/total_count": acc.total_count,
                "eval/sample_mse": mse,
                "eval/sample_mse_masked": mse_m,
                "eval/sample_mse_clamped": mse_c,
                "eval/outlier_ratio": outlier_ratio,
            }
            if acc.legacy_num_pots > 0:
                metrics["eval/mse_score"] = acc.legacy_score_sum / acc.legacy_num_pots
            tag = "sample"
        else:
            metrics = {
                f"eval/{prefix}_valid_count": acc.valid_count,
                f"eval/{prefix}_decode_fail_count": acc.fail_count,
                f"eval/{prefix}_decode_fail_rate": fail_rate,
                f"eval/{prefix}_total_count": acc.total_count,
                f"eval/{prefix}_sample_mse": mse,
                f"eval/{prefix}_sample_mse_masked": mse_m,
                f"eval/{prefix}_sample_mse_clamped": mse_c,
                f"eval/{prefix}_outlier_ratio": outlier_ratio,
            }
            tag = prefix

        log_msg = (
            f"[Eval/{tag}] step={self.completed_steps} | "
            f"sample_mse={mse:.6f} | masked={mse_m:.6f} | clamped={mse_c:.6f} | "
            f"valid={acc.valid_count}/{acc.total_count} | fail_rate={fail_rate:.3f}"
        )
        return metrics, log_msg

    def _log_eval_metrics(self, stats: dict, step_metrics: dict, *, prefix: str) -> dict:
        """All-reduce eval counters and log to wandb on rank-0."""
        reduced = self._all_reduce_eval_stats(stats)

        if self.accelerator.is_main_process:
            eval_metrics, log_msg = self._format_eval_log(prefix, reduced, legacy=False)
            log_wandb(self, eval_metrics, wandb=wandb, logger=logger, step=self.completed_steps)
            logger.info(log_msg)
            self._tb_log_eval(eval_metrics)
            step_metrics.update(eval_metrics)

        self.accelerator.wait_for_everyone()
        return step_metrics

    def _log_eval_metrics_legacy(self, stats: dict, step_metrics: dict) -> dict:
        """Legacy eval metrics (train dataloader sampling) for non-mixture datasets."""
        reduced = self._all_reduce_eval_stats(stats)

        if self.accelerator.is_main_process:
            eval_metrics, log_msg = self._format_eval_log("", reduced, legacy=True)
            log_wandb(self, eval_metrics, wandb=wandb, logger=logger, step=self.completed_steps)
            logger.info(log_msg)
            self._tb_log_eval(eval_metrics)
            step_metrics.update(eval_metrics)

        self.accelerator.wait_for_everyone()
        return step_metrics

    def eval_action_model(self, step_metrics: dict | None = None) -> dict:
        """Evaluate action prediction on dedicated eval dataloaders when available."""
        if step_metrics is None:
            step_metrics = {}

        eval_num_batches = getattr(self.config.trainer, "eval_num_batches", 1)

        if self.vla_eval_dataloaders:
            for split_key in sorted(self.vla_eval_dataloaders.keys()):
                stats = self._eval_split_batches(split_key, eval_num_batches)
                step_metrics = self._log_eval_metrics(stats, step_metrics, prefix=split_key)
            return step_metrics

        stats = self._eval_train_sample_batches(eval_num_batches)
        return self._log_eval_metrics_legacy(stats, step_metrics)

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """Accumulate one finite microbatch and report actual optimizer updates."""
        with accumulation_context(self.accelerator, self.model):
            losses = self.algorithm.compute_loss(self.model, batch_vla)
            action_loss = losses.action_loss
            total_loss = losses.total_loss

            skip_nonfinite_loss = bool(getattr(self.config.trainer, "skip_nonfinite_loss", False))
            extra_metrics = self.algorithm.diagnostic_metrics(losses)
            if skip_nonfinite_loss:
                finite_loss = torch.isfinite(total_loss.detach())
                if dist.is_available() and dist.is_initialized():
                    finite_tensor = finite_loss.to(device=total_loss.device, dtype=torch.float32)
                    dist.all_reduce(finite_tensor, op=dist.ReduceOp.MIN)
                    finite_loss = finite_tensor.bool()
                raw_loss_value = float(total_loss.detach().float().item())
                if not bool(finite_loss.item()):
                    # No backward ran: preserve pending finite gradients and
                    # let the next finite microbatch fill this accumulation slot.
                    skip_microbatch(self.accelerator, self.model)
                    if self.accelerator.is_main_process:
                        logger.warning(
                            "Skipping non-finite training microbatch at completed_step=%s: loss=%s",
                            self.completed_steps,
                            raw_loss_value,
                        )
                    return {
                        "action_dit_loss": raw_loss_value,
                        "loss/raw_action_dit_loss": raw_loss_value,
                        "train/nonfinite_loss": 1.0,
                        "train/skipped_step": 1.0,
                        "train/optimizer_step_completed": 0.0,
                        **extra_metrics,
                    }

            backward_loss(self.accelerator, self.model, total_loss)
            grad_metrics = {}

            deepspeed = is_deepspeed_engine(self.model)

            def record_grad_metrics(grad_norm):
                if deepspeed:
                    # The engine computes its current global norm in step();
                    # inspect partition/module gradients before it clears them.
                    if self._grad_monitor_enabled() and self._should_monitor_grad_modules():
                        grad_metrics.update(self._grad_module_metrics())
                else:
                    grad_metrics.update(self._grad_metrics_after_backward(grad_norm))

            result = optimizer_update(
                self.accelerator,
                self.model,
                self.optimizer,
                self.lr_scheduler,
                gradient_clipping=self.config.trainer.gradient_clipping,
                before_step=record_grad_metrics,
            )
            if deepspeed and result.updated:
                grad_metrics.update(self._grad_metrics_after_backward(result.grad_norm, collect_module_metrics=False))
            param_metrics = self._param_metrics_after_step() if result.updated else {}

        metrics = {
            "action_dit_loss": action_loss.item(),
            "train/optimizer_step_completed": float(result.updated),
            "train/skipped_step": float(result.skipped),
        }
        metrics.update(grad_metrics)
        metrics.update(param_metrics)
        if skip_nonfinite_loss:
            metrics["loss/raw_action_dit_loss"] = action_loss.item()
            metrics["train/nonfinite_loss"] = 0.0
        metrics.update(self.algorithm.loss_metrics(losses))
        return metrics

    def _finalize_training(self):
        """Training end processing."""
        # ZeRO-3 state gathering requires every rank to participate.
        state_dict = self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            self._write_model_weights(state_dict, final_checkpoint, "")
            (Path(final_checkpoint) / "trainer_state.json").write_text(
                json.dumps({"global_step": int(self.completed_steps)}, indent=2) + "\n",
                encoding="utf-8",
            )
            self._save_accessed_config()
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process:
            finish_wandb(self, wandb=wandb, logger=logger)
            if getattr(self, "tb_writer", None) is not None:
                self.tb_writer.close()

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = upgrade_legacy_keys(cfg)
    validate_rtc_training_inputs(cfg)
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    vla = build_policy(cfg)
    if accelerator.distributed_type != DistributedType.DEEPSPEED:
        # Without ZeRO's fp32 master weights, keep parameters in fp32 and rely
        # on bf16 autocast in the training objective.
        vla = vla.float()
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    vla_eval_dataloaders = prepare_eval_data(cfg=cfg) or {}
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        vla_eval_dataloaders=vla_eval_dataloaders,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    accelerator.wait_for_everyone()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="configs/train_humanoid.yaml",
        help="Path to YAML config",
    )
    parser.add_argument("--rtc_config_yaml", help="Optional RTC overlay applied before CLI overrides.")
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    if args.rtc_config_yaml:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(args.rtc_config_yaml))
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    main(cfg)
