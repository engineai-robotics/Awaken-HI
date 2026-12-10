# Third-Party Notices

This repository contains or adapts software from the projects below. The
top-level Apache License 2.0 applies to original contributions unless a file
header or this notice states otherwise. Third-party components remain subject
to their respective licenses.

## StarVLA

- Source: https://github.com/starVLA/starVLA
- License: StarVLA MIT license
- License text: [`LICENSES/StarVLA-LICENSE.txt`](LICENSES/StarVLA-LICENSE.txt)
- Copyright: StarVLA Team and the contributors identified in the source files

Portions of the training pipeline, Qwen3-VL integration, flow-matching model,
and LeRobot data integration were adapted from StarVLA. Existing attribution
and modification notices are retained in the relevant files.

## NVIDIA Isaac GR00T

- Source: https://github.com/NVIDIA/Isaac-GR00T
- License: Apache License 2.0
- License text: [`LICENSE`](LICENSE)
- Copyright: NVIDIA CORPORATION & AFFILIATES

The LeRobot data components and flow-matching DiT components identified by
their NVIDIA copyright headers are adapted from NVIDIA Isaac GR00T. Those
files remain licensed under Apache License 2.0.

## Hugging Face LeRobot

- Source: https://github.com/huggingface/lerobot
- License: Apache License 2.0
- License text: [`LICENSE`](LICENSE)
- Copyright: The Hugging Face Inc. team and LeRobot contributors

`posttrain/data/image_transforms.py` is adapted from LeRobot image transforms.

## Diffusion Policy

- Source: https://github.com/real-stanford/diffusion_policy
- License: MIT
- License text:
  [`LICENSES/Diffusion-Policy-MIT.txt`](LICENSES/Diffusion-Policy-MIT.txt)
- Copyright: Columbia Artificial Intelligence and Robotics Lab

The rotation conversion utility in
`posttrain/data/transform/state_action.py` is adapted from Diffusion Policy.

## msgpack-numpy

- Source: https://github.com/lebedov/msgpack-numpy
- License: BSD 3-Clause
- License text:
  [`LICENSES/msgpack-numpy-BSD-3-Clause.txt`](LICENSES/msgpack-numpy-BSD-3-Clause.txt)
- Copyright: 2013-2022 Lev E. Givon

`posttrain/server/msgpack_numpy.py` is adapted from msgpack-numpy.

## Qwen3-VL

- Source: https://github.com/QwenLM/Qwen3-VL

Qwen3-VL is used as an external model and runtime dependency. Model weights,
datasets, and other external artifacts are not covered by this repository's
code license. Users must review the terms supplied with each artifact.
