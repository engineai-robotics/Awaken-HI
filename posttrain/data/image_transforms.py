# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Adapted from LeRobot and substantially modified by EngineAI.
"""Opt-in LeRobot-style image augmentation, applied after decoding/cache reads.

Only training dataloaders wrap their collator. Dataset/eval/inference consumers
keep their existing behavior. All randomness uses torch's worker-seeded RNG.
"""

from copy import deepcopy
import math

import torch
from omegaconf import OmegaConf
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F


DEFAULT_TRANSFORMS = {
    "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}},
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}},
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}},
    "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}},
    "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}},
    "affine": {
        "weight": 1.0, "type": "RandomAffine",
        "kwargs": {"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]},
    },
}


def _as_bool(value, name):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError(f"image_transforms.{name} must be true or false, got {value!r}")


def _plain_config(cfg):
    # AccessTrackedConfig exposes unwrap(); workers must not retain its tracker.
    if hasattr(cfg, "unwrap"):
        cfg = cfg.unwrap()
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    return deepcopy(cfg) if cfg is not None else {}


class SharpnessJitter(v2.Transform):
    """Apply a uniformly sampled sharpness factor (1 is the original image)."""

    def __init__(self, sharpness=(0.5, 1.5)):
        super().__init__()
        if isinstance(sharpness, (int, float)):
            if sharpness < 0:
                raise ValueError("sharpness must be nonnegative")
            sharpness = (max(0.0, 1.0 - sharpness), 1.0 + sharpness)
        if len(sharpness) != 2 or not 0 <= sharpness[0] <= sharpness[1] or not math.isfinite(sharpness[1]):
            raise ValueError("sharpness must be a finite, ordered nonnegative pair")
        self.sharpness = tuple(sharpness)

    def make_params(self, flat_inputs):
        return {"sharpness_factor": torch.empty(1).uniform_(*self.sharpness).item()}

    def transform(self, inpt, params):
        return self._call_kernel(F.adjust_sharpness, inpt, **params)


class ImageTransforms(torch.nn.Module):
    """Sample exactly min(max_num_transforms, active transforms), without replacement.

    Defaults match LeRobot: disabled, six equal-weight candidates, three chosen,
    fixed application order. ``prob`` gates the whole pipeline per image; its
    default of 1.0 preserves the existing RNG sequence. An explicit ``tfs``
    mapping replaces the candidates.
    """

    def __init__(self, cfg=None):
        super().__init__()
        cfg = _plain_config(cfg)
        unknown = set(cfg) - {"enable", "prob", "max_num_transforms", "random_order", "tfs"}
        if unknown:
            raise ValueError(f"Unknown image_transforms options: {sorted(unknown)}")
        self.enable = _as_bool(cfg.get("enable", False), "enable")
        probability = cfg.get("prob", 1.0)
        try:
            self.prob = float(probability)
        except (TypeError, ValueError) as exc:
            raise ValueError("image_transforms.prob must be a finite number in [0, 1]") from exc
        if isinstance(probability, bool) or not math.isfinite(self.prob) or not 0 <= self.prob <= 1:
            raise ValueError("image_transforms.prob must be a finite number in [0, 1]")
        self.random_order = _as_bool(cfg.get("random_order", False), "random_order")
        max_num = cfg.get("max_num_transforms", 3)
        if isinstance(max_num, bool) or not isinstance(max_num, int) or max_num < 0:
            raise ValueError("image_transforms.max_num_transforms must be a nonnegative integer")
        registry = {"ColorJitter": v2.ColorJitter, "SharpnessJitter": SharpnessJitter, "RandomAffine": v2.RandomAffine}
        self.transforms = torch.nn.ModuleList()
        self.names = []
        self.has_affine = False
        weights = []
        for name, spec in cfg.get("tfs", DEFAULT_TRANSFORMS).items():
            weight = float(spec.get("weight", 1.0))
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"image_transforms.tfs.{name}.weight must be finite and nonnegative")
            if weight == 0:
                continue
            kind = spec.get("type")
            if kind not in registry:
                raise ValueError(f"Unsupported image transform {kind!r}; choose from {list(registry)}")
            self.transforms.append(registry[kind](**spec.get("kwargs", {})))
            self.names.append(name)
            weights.append(weight)
            self.has_affine |= kind == "RandomAffine"
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32), persistent=False)
        self.n_subset = min(max_num, len(weights))

    @property
    def active(self):
        return self.enable and self.prob > 0 and self.n_subset > 0

    def forward(self, image):
        if not self.active:
            return image
        if self.prob < 1.0 and torch.rand(()).item() >= self.prob:
            return image
        indices = torch.multinomial(self.weights, self.n_subset, replacement=False)
        if not self.random_order:
            indices = indices.sort().values
        for index in indices.tolist():
            image = self.transforms[index](image)
        return image


class ImageAugmentationCollator:
    """Worker-picklable wrapper; preserves clean samples, labels and raw logs.

    PIL views are independently sampled like LeRobot camera keys. UniT normalized
    tensors are augmented in RGB space before its collator derives the VLM PIL,
    so all consumers see the same observation.
    """

    def __init__(self, collate_fn, transforms):
        self.collate_fn = collate_fn
        self.transforms = transforms

    def _normalized_image(self, image):
        mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        rgb = (image * std + mean).clamp(0, 1)
        augmented = self.transforms(rgb)
        if augmented is rgb:
            return image
        return (augmented - mean) / std

    def __call__(self, batch):
        augmented = []
        for sample in batch:
            item = dict(sample)
            if "obs_image" in item:
                raise RuntimeError("obs_image batches are not supported")
            else:
                item["image"] = [self.transforms(image) for image in item["image"]]
            augmented.append(item)
        return self.collate_fn(augmented)


def make_train_image_collator(collate_fn, data_cfg):
    """Build the opt-in training wrapper; eval should keep its original collator."""
    transforms = ImageTransforms(data_cfg.get("image_transforms"))
    if not transforms.active:
        return collate_fn
    # Affine changes pixel geometry. These existing targets/masks are computed
    # for the original camera and are not transformed by this image-only layer.
    if transforms.has_affine and (
        _as_bool(data_cfg.get("include_extra_target", False), "include_extra_target")
        or data_cfg.get("CoT_answer") == "bbox"
    ):
        raise ValueError(
            "Affine image augmentation cannot be combined with extra geometric targets or bbox labels. "
            "Set the affine transform weight to 0 in image_transforms.tfs for this training run."
        )
    return ImageAugmentationCollator(collate_fn, transforms)


def make_image_eval_dataloader(train_loader):
    """Remove image augmentation/resolution draws for fallback evaluation.

    Preserve the prepared loader's (possibly distributed) batch sampler, but use
    separate workers so persistent training workers never change their collator.
    Dataset preprocessing predating this module is unchanged.
    """
    from torch.utils.data import DataLoader
    from posttrain.data.image_resolution import make_fixed_resolution_eval_dataset

    base = getattr(train_loader, "base_dataloader", train_loader)
    dataset = make_fixed_resolution_eval_dataset(base.dataset)
    collate_fn = base.collate_fn
    if isinstance(collate_fn, ImageAugmentationCollator):
        collate_fn = collate_fn.collate_fn
    if dataset is base.dataset and collate_fn is base.collate_fn:
        return train_loader
    generator = None
    if base.generator is not None:
        generator = torch.Generator(device=base.generator.device)
        generator.set_state(base.generator.get_state())
    return DataLoader(
        dataset,
        batch_sampler=base.batch_sampler,
        collate_fn=collate_fn,
        num_workers=base.num_workers,
        pin_memory=base.pin_memory,
        timeout=base.timeout,
        worker_init_fn=base.worker_init_fn,
        multiprocessing_context=base.multiprocessing_context,
        generator=generator,
        prefetch_factor=base.prefetch_factor,
        persistent_workers=base.persistent_workers,
    )
