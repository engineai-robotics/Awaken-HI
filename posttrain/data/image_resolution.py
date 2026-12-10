"""Opt-in, per-image training resolutions for the LeRobot loader.

Resize from decoded pixels in the dataset, before photometric augmentation.
Evaluation retains the historical 224px input without changing training data.
"""

import copy

import torch
from omegaconf import OmegaConf


def parse_train_image_sizes(data_cfg):
    """None preserves the old 224px path; otherwise choose uniformly per view."""
    sizes = data_cfg.get("train_image_sizes") if data_cfg is not None else None
    if sizes is None:
        return None
    if hasattr(sizes, "unwrap"):
        sizes = sizes.unwrap()
    if OmegaConf.is_config(sizes):
        sizes = OmegaConf.to_container(sizes, resolve=True)
    if not isinstance(sizes, (list, tuple)) or not sizes:
        raise ValueError("train_image_sizes must be a nonempty list of square image sizes, or null")
    if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32 for size in sizes):
        raise ValueError("train_image_sizes entries must be positive integers divisible by 32 for Qwen3-VL")
    if len(set(sizes)) != len(sizes):
        raise ValueError("train_image_sizes entries must be unique for uniform sampling")
    return tuple(sizes)


def choose_image_size(sizes):
    """Draw once per image using the worker-seeded Torch RNG, without cropping."""
    if sizes is None:
        return (224, 224)
    size = sizes[0] if len(sizes) == 1 else sizes[int(torch.randint(len(sizes), ()).item())]
    return (size, size)


def make_fixed_resolution_eval_dataset(dataset):
    """Clone only dataset shells that need a fixed resize for fallback eval.

    Large metadata and read-only indices stay shared. The training dataset and
    its workers keep their own resolution policy; no train/eval mode toggles.
    """
    components = getattr(dataset, "datasets", None)
    cloned_components = None
    if components is not None:
        cloned_components = [make_fixed_resolution_eval_dataset(item) for item in components]
        if all(a is b for a, b in zip(components, cloned_components)):
            cloned_components = None
    if getattr(dataset, "_train_image_sizes", None) is None and cloned_components is None:
        return dataset
    result = copy.copy(dataset)
    if getattr(dataset, "_train_image_sizes", None) is not None:
        result._train_image_sizes = None
    if cloned_components is not None:
        result.datasets = cloned_components
    return result
