"""Build the training dataloader for one LeRobot root or virtual union."""

from pathlib import Path

import torch.distributed as dist
from accelerate.logging import get_logger
from torch.utils.data import DataLoader

from posttrain.data.api import collate_fn, get_vla_dataset
from posttrain.data.image_transforms import make_train_image_collator

logger = get_logger(__name__)


def build_dataloader(cfg, dataset_py="lerobot_datasets"):
    """Build a training loader. Image augmentation stays off unless configured."""
    if dataset_py != "lerobot_datasets":
        raise ValueError(f"Unsupported dataset_py: {dataset_py}")

    vla_dataset_cfg = cfg.datasets.vla_data
    collator = make_train_image_collator(None, vla_dataset_cfg)
    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    num_workers = int(vla_dataset_cfg.get("num_workers", 4))
    persistent_workers = bool(vla_dataset_cfg.get("persistent_workers", False)) and num_workers > 0
    pin_memory = bool(vla_dataset_cfg.get("pin_memory", False))
    dataloader_kwargs = dict(
        batch_size=vla_dataset_cfg.per_device_batch_size,
        collate_fn=collate_fn,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = int(vla_dataset_cfg.get("prefetch_factor", 2))
    loader = DataLoader(dataset, **dataloader_kwargs)
    if collator is not None:
        collator.collate_fn = loader.collate_fn
        loader.collate_fn = collator

    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(
            f"[build_dataloader] num_workers={num_workers} "
            f"persistent_workers={persistent_workers} pin_memory={pin_memory}"
        )
        dataset.save_dataset_statistics(Path(cfg.output_dir) / "dataset_statistics.json")
    return loader
