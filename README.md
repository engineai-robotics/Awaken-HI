<p align="center">
  <img src="docs/assets/engineai-logo.png" alt="EngineAI · 众擎" width="400" />
</p>

<h3 align="center" class="project-title">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/awaken-hi-title-dark.png">
    <img src="docs/assets/awaken-hi-title-light.png" width="236" alt="Awaken-HI:">
  </picture>
</h3>

<p align="center"><strong>Scaling Humanoid Intelligence with Whole-Body Human Experience</strong></p>

<p align="center">
  <a href="https://engineai-robotics.github.io/Awaken-HI/"><img src="docs/assets/badges/project-page.svg" height="22" alt="Project Page" /></a>
  <a href="https://arxiv.org/abs/2611.26420"><img src="docs/assets/badges/paper.svg" height="22" alt="Technical Report" /></a>
  <a href="https://huggingface.co/EngineAI-Embodied/Awaken-HI"><img src="docs/assets/badges/model.svg" height="22" alt="Awaken-HI Model" /></a>
  <a href="https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human"><img src="docs/assets/badges/data.svg" height="22" alt="Awaken-Human Real-World Data" /></a>
  <a href="https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim"><img src="docs/assets/badges/sim.svg" height="22" alt="Awaken-Human-Sim Simulation Data" /></a>
</p>

<p align="center">
  <img src="docs/assets/engine-hi-teaser.webp" width="960" alt="Awaken-HI teaser showing Awaken-Human data, human pretraining, robot post-training, and T800 scaling and generalization results">
</p>

## ✨ Highlights

- **Awaken-HI** is a VLA model for humanoid loco-manipulation that predicts human motion and retargeted robot actions with one action expert.
- **Awaken-Human** provides 50,000 hours of first-person stereo video aligned with full-body human motion across diverse tasks and settings.
- **Scaling and generalization.** With more human pretraining data, action prediction error fell according to an empirical scaling law and real-robot success rose. The policy handled objects unseen in robot post-training and new object–destination pairings.

## 🚀 Getting Started

| I want to... | Guide |
| :--- | :--- |
| Set up the environment | [Installation](#installation) |
| Download pretrained model weights | [Model Checkpoints](https://huggingface.co/EngineAI-Embodied/Awaken-HI) |
| Fine-tune on real-robot data | [Real-Robot Post-Training](#real-robot-post-training) |
| Fine-tune on simulation data | [Simulation Post-Training](examples/awaken_mark/README.md) |
| Connect a policy to Awaken-Mark | [Simulation Evaluation Interface](examples/awaken_mark/README.md#start-the-policy-server) |
| Run synchronous inference | [Sync Inference](#synchronous-inference) |
| Run real-time chunking inference | [RTC Inference](#inference-time-rtc) |

## 📋 TODO

We release project resources in stages.

<p>
  ☑ <del>Technical report</del><br>
  ☑ <del>Dataset</del><br>
  ☑ <del>Code, including inference code</del><br>
  ☑ <del>Model weights</del><br>
  ☑ <del>Simulation training & evaluation interface</del><br>
  ☑ <del>RTC training support</del>
</p>

## 🎬 Real-robot demos

Highlights from two continuous T800 rollouts, shown at 1.5–4× speed.

### 🏠 Household

<table align="center">
  <tr>
    <th width="33%">Bimanual sorting</th>
    <th width="33%">Garment hanging</th>
    <th width="33%">Laundry basket transfer</th>
  </tr>
  <tr>
    <td align="center"><a href="docs/assets/task-demos/t6.gif"><img src="docs/assets/task-demos/t6.gif" width="320" alt="T800 grasps a cup and a toy car, turns, and sorts them into separate bins"></a></td>
    <td align="center"><a href="docs/assets/task-demos/t7.gif"><img src="docs/assets/task-demos/t7.gif" width="320" alt="T800 lifts a garment from a table and hangs it on a rack"></a></td>
    <td align="center"><a href="docs/assets/task-demos/t8.gif"><img src="docs/assets/task-demos/t8.gif" width="320" alt="T800 opens a wardrobe, crouches to lift a laundry basket, and sets it on the floor"></a></td>
  </tr>
</table>

### 🏭 Factory

<table align="center">
  <tr>
    <th width="33%">Black item pickup</th>
    <th width="33%">Middle-shelf placement</th>
    <th width="33%">Upper-shelf placement</th>
  </tr>
  <tr>
    <td align="center"><a href="docs/assets/task-demos/t2.gif"><img src="docs/assets/task-demos/t2.gif" width="320" alt="T800 picks up a black item from a cart"></a></td>
    <td align="center"><a href="docs/assets/task-demos/t3.gif"><img src="docs/assets/task-demos/t3.gif" width="320" alt="T800 places the black item on the middle shelf"></a></td>
    <td align="center"><a href="docs/assets/task-demos/t5.gif"><img src="docs/assets/task-demos/t5.gif" width="320" alt="T800 places the white item on the upper shelf"></a></td>
  </tr>
</table>

## 🧠 Method

Awaken-HI is a vision-language-action model for whole-body mobile manipulation.

<p align="center">
  <img src="docs/assets/engine-hi-method-full.webp" width="960" alt="Animated Awaken-HI architecture showing ego pretraining on towel folding and robot fine-tuning on cart picking">
</p>

## 📊 Benchmark results

| Evaluation | π₀.₅ | GR00T N1.7 | Awaken-HI |
| :--- | ---: | ---: | ---: |
| Eight individual tasks (mean) | 57.5% | 58.75% | **93.75%** |
| Industrial stocking task | 10% | 30% | **90%** |
| Household tidying task | 20% | 10% | **80%** |
| Four unseen object–destination pairings (mean) | 10% | 17.5% | **90%** |

## 📂 Repository layout

This repository provides post-training and inference code for Awaken-HI. The model combines a Qwen3-VL-2B backbone with a flow-matching DiT action head and predicts 50-step action chunks at 30 Hz. Root motion is represented in a yaw-aligned local frame anchored at the current state.

```text
configs/        Training and DeepSpeed configurations
posttrain/
  data/         LeRobot loading, sampling, transforms, and normalization
  model/        Qwen3-VL backbone, DiT action head, policy, and registry
  train/        Accelerate training pipeline
  server/       Sync/RTC inference and WebSocket serving
scripts/        Training, checkpoint export, and validation utilities
examples/       In-process Sync and RTC inference examples
tests/          Unit and contract tests
docs/           Project page assets and static site
```

## Awaken-Mark simulation testing

See the [Awaken-Mark example](examples/awaken_mark/README.md) to fine-tune Awaken-HI on the [Awaken-Human-Sim](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim) dataset, [run inference with the Policy Server](examples/awaken_mark/README.md#start-the-policy-server), and test the T800 WebSocket v2 endpoint locally without installing a simulator.

Official closed-loop evaluation currently runs on the Awaken-Mark platform. We plan to open-source the platform in a future release.

<a name="installation"></a>

## 🛠️ Installation

The recommended environment is Linux x86_64 with Python 3.10 and a CUDA-capable GPU.

### uv

`uv.lock` provides a reproducible CUDA 13 environment with PyTorch, FlashAttention 2, and all project dependencies:

```bash
uv sync --group dev
```

The NVIDIA driver must support CUDA 13. A system CUDA toolkit is not required.

### pip

For other CUDA versions, install compatible builds of `torch` and `torchvision`, then install the remaining dependencies:

```bash
pip install -r requirements-dev.txt
pip install flash-attn --no-build-isolation  # optional
```

The default configuration uses FlashAttention 2. If it is unavailable, switch to SDPA:

```bash
# Training
bash scripts/train.sh --framework.qwenvl.attn_implementation sdpa

# Inference server
python -m posttrain.server.websocket_server ... \
  --config_override framework.qwenvl.attn_implementation=sdpa
```

The Qwen3-VL-2B-Instruct weights are also required. Use either a local path or the Hugging Face model ID `Qwen/Qwen3-VL-2B-Instruct`.

## 📦 Checkpoint bundle

Pretrained model weights are available on Hugging Face at [EngineAI-Embodied/Awaken-HI](https://huggingface.co/EngineAI-Embodied/Awaken-HI). Each checkpoint is loaded with the configuration and normalization statistics from its run directory:

```text
<run_dir>/
├── config.yaml
├── dataset_statistics.json
└── checkpoints/
    └── steps_N_pytorch_model.pt
```

Checkpoint loading is strict: missing or unexpected model parameters cause an error. The backbone location can be overridden with `BASE_VLM` during training or `--base_vlm` during inference.

Export a training checkpoint as a standalone inference bundle with:

```bash
python scripts/export_checkpoint.py \
  --checkpoint /path/to/run/checkpoints/steps_30000_pytorch_model.pt \
  --output /path/to/policy_30k \
  --set framework.qwenvl.base_vlm=Qwen/Qwen3-VL-2B-Instruct
```

## 🗂️ Dataset preparation

`DATASET_PATH` may point to a LeRobot v2 dataset or a virtual union of multiple datasets.

### LeRobot dataset

Expected layout:

```text
<dataset>/
├── meta/
│   ├── info.json
│   ├── modality.json
│   ├── episodes.jsonl
│   ├── tasks.jsonl
│   └── stats_local_root.json
├── data/chunk-XXX/episode_XXXXXX.parquet
└── videos/chunk-XXX/<camera-key>/episode_XXXXXX.mp4
```

`observation.state` and `action` are 57-dimensional vectors sampled at 30 Hz. `meta/modality.json` must define the following slices for both state and action:

| Key | Slice | Description |
| :--- | ---: | :--- |
| `dof_pos` | `0:29` | Joint positions in radians |
| `gripper` | `48:50` | Left and right gripper values |
| `gmr_root_pos` | `50:53` | Root position in the world frame |
| `gmr_root_rot` | `53:57` | Root quaternion in `wxyz` order |

Set `"quaternion_order": "wxyz"` for `action.gmr_root_rot`. Slices `29:48` are not used by the default recipe. The expected image modality is `video.head_left`; language instructions come from `annotation.human.action.task_description`.

The 29 joints are ordered as follows:

| Indices | Joints |
| ---: | :--- |
| 0–5 | Left leg: hip pitch, hip roll, hip yaw, knee pitch, ankle pitch, ankle roll |
| 6–11 | Right leg, in the same order |
| 12 | Torso yaw |
| 13–19 | Left arm: shoulder pitch, shoulder roll, shoulder yaw, elbow pitch, elbow yaw, wrist pitch, wrist roll |
| 20–26 | Right arm, in the same order |
| 27–28 | Head pitch, head yaw |

The data pipeline converts each sample to:

- **State (37D):** local root rotation (6D), 29 joint positions, and 2 gripper values.
- **Action (40D):** local root displacement (3D), local root rotation (6D), 29 joint positions, and 2 gripper values.

### Virtual dataset union

To combine datasets without copying them, create a directory containing `union_manifest.json`:

```json
{
  "format": "virtual_lerobot_union_v1",
  "components": ["sources/site_a", "/absolute/path/to/site_b"]
}
```

Relative paths are resolved from the union directory. The union's `meta/stats_local_root.json` is used for all components. Dataset and trajectory weights are balanced by default.

Use `SAMPLING_REPEAT_RULES` to upsample matching components:

```bash
export SAMPLING_REPEAT_RULES='[
  {"name":"site_b_x3","dataset_pattern":"site_b*","repeat":3}
]'
```

### Normalization statistics

`meta/stats_local_root.json` must contain:

- `abs`: `mean`, `std`, `min`, `max`, `q01`, and `q99` for the raw 57-dimensional state and action.
- `local_root`: the same structure, with action entries `50:53` replaced by statistics for yaw-aligned root displacement over 50-step chunks.
- `__local_root_provenance__`: generation metadata, including `"state_ref": true` and `"chunk_size": 50`.

State and action values are normalized with `q01` and `q99`; rotation 6D is not normalized. Training reads these statistics from `meta/stats_local_root.json`. For a training-only LeRobot v2 directory, you can generate this file with the [Awaken-Mark `--compute-stats` command](examples/awaken_mark/README.md#splits-and-statistics). Root displacement must be computed with `posttrain.data.transform.root_frame.encode_local_root_from_reference`, using the current observation state as the reference.

The default preflight accepts provenance methods `exact_full` and `native_exact_full_valid_ranges`. Set `REQUIRE_EXACT_STATS=0` to allow other methods with a warning.

To migrate statistics stored under different keys:

```bash
python scripts/migrate_stats.py --dataset /path/to/dataset_or_union \
  --input-name meta/old_stats.json \
  --profile-key OLD_PROFILE_NAME \
  --provenance-key OLD_PROVENANCE_NAME
```

`scripts/train.sh` prewarms dataset step-index caches by default. To run this step separately:

```bash
python scripts/prewarm_step_cache.py \
  --dataset-path /path/to/dataset_or_union \
  --splits train,test
```

<a name="real-robot-post-training"></a>

## 🏋️ Training

The default recipe uses bf16 and DeepSpeed ZeRO-2 with:

- DiT-M, 50-step chunks, and four flow-matching repeats per sample
- 224 × 224 images and PyAV video decoding
- Per-device batch size 16 and 30,000 optimizer steps
- Learning rates of `1e-4` for the action model and `1e-5` for Qwen3-VL
- 2,000 warmup steps followed by cosine decay
- Checkpoints every 15,000 steps

Set the required paths and start training:

```bash
export BASE_VLM=/path/to/Qwen3-VL-2B-Instruct
export DATASET_PATH=/path/to/dataset_or_union
export CHECKPOINT_PATH=/path/to/policy/checkpoints/steps_N_pytorch_model.pt
export RUN_ID=my-posttrain
export GPUS_PER_NODE=8

bash scripts/train.sh
```

Outputs are written to `./playground/Checkpoints/$RUN_ID`. Common environment variables include:

| Variable | Default | Description |
| :--- | ---: | :--- |
| `GPUS_PER_NODE` | `8` | Processes per node; use `1` for one GPU |
| `PER_DEVICE_BATCH_SIZE` | `16` | Batch size per GPU |
| `MAX_TRAIN_STEPS` | `30000` | Number of optimizer steps |
| `ACTION_MODEL_LR` | `1e-4` | Action-model learning rate |
| `BACKBONE_LR` | `1e-5` | Qwen3-VL learning rate |
| `PREWARM_STEPS_CACHE` | `1` | Prebuild dataset step-index caches |
| `WANDB_MODE` | `offline` | Weights & Biases mode |

For multi-node training, set `NUM_MACHINES`, `MACHINE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` on every node. Additional arguments are forwarded as config overrides:

```bash
GPUS_PER_NODE=1 PER_DEVICE_BATCH_SIZE=8 bash scripts/train.sh
```

### Training-time RTC

To train a prefix-conditioned policy, set the paths above and choose a fresh `RUN_ID`. The [RTC overlay](configs/rtc_humanoid.yaml) keeps up to 10 leading actions clean, assigns them the clean timestep, and computes loss on the remaining valid actions. Ordinary training stays the default.

```bash
RUN_ID=my-posttrain-rtc RTC_TRAINING=1 bash scripts/train.sh
```

To resume an interrupted RTC run from its latest checkpoint, reuse the original `RUN_ID`.

```bash
RUN_ID=my-posttrain-rtc RTC_TRAINING=1 bash scripts/train.sh --trainer.is_resume true
```

Set `RTC_CONFIG_YAML` to use a custom overlay. The trainer merges `--rtc_config_yaml configs/rtc_humanoid.yaml` after `configs/train_humanoid.yaml` and before command-line overrides. Check that `meta/stats_local_root.json` has matching `__local_root_provenance__` and that the two state grippers are absolute values ordered left then right. Set `RTC_VERIFIED_GRIPPER_SEMANTICS` to record the dataset convention in `rtc_contract.state_gripper_semantics`. This label does not transform the data.

Keep the run's `config.yaml` and `dataset_statistics.json` with the weights. When exporting a trained run with `scripts/export_checkpoint.py`, keep the generated `<checkpoint>.rtc.json` alongside the weights for digest verification.

## ⚡ Inference

Inference APIs use the following 38-dimensional simulator layout:

```text
root_pos[0:3] | root_quat_wxyz[3:7] | dof_pos[7:36] | gripper[36:38]
```

Each successful request returns `actions` with shape `(50, 38)`.

### WebSocket server

```bash
python -m posttrain.server.websocket_server \
  --ckpt_path /path/to/policy/checkpoints/steps_N_pytorch_model.pt \
  --base_vlm /path/to/Qwen3-VL-2B-Instruct \
  --host 0.0.0.0 \
  --port 10101 \
  --device cuda \
  --use_bf16
```

The server sends a msgpack metadata frame when a client connects. Requests and responses are also msgpack maps. A basic inference request is:

```python
{
    "__rpc__": "infer",
    "request_id": "request-1",
    "payload": {
        "observation/image": rgb_uint8_hwc,
        "observation/state": state_38,
        "prompt": "pick up the cup",
    },
}
```

Use `--quat_order xyzw` for clients that provide `xyzw` quaternions, or `--stats_path` to specify a normalization file. Run one request without a socket with:

```bash
python -m posttrain.server.smoke \
  --ckpt_path "$CKPT" \
  --base_vlm "$BASE_VLM"
```

### Synchronous inference

Sync inference returns a complete action chunk. Execute it from the first step, then request the next chunk:

```python
from posttrain.server.sync_infer import load_policy

policy = load_policy(
    ckpt_path,
    device="cuda",
    base_vlm="/path/to/Qwen3-VL-2B-Instruct",
)
result = policy.infer(image=rgb, state=state_38, prompt="pick up the cup")
if result["ready"]:
    execute(result["actions"])
```

See the runnable example:

```bash
python examples/sync_infer.py \
  --ckpt "$CKPT" \
  --base_vlm "$BASE_VLM" \
  --prompt "pick up the cup"
```

### Inference-time RTC

Real-time chunking (RTC) overlaps action execution with generation of the next chunk. The client supplies the unexecuted tail of the previous chunk and the expected inference delay. The sampler uses this prefix to improve continuity between chunks.

```python
from posttrain.server.inference_rtc import load_policy

policy = load_policy(
    ckpt_path,
    device="cuda",
    base_vlm="/path/to/Qwen3-VL-2B-Instruct",
)
first = policy.infer(image=rgb, state=state_38, prompt=prompt)
delay = policy.delay_steps(first["latency_ms"] / 1000)
prefix = first["actions"][executed:]
next_chunk = policy.infer(
    image=rgb_next,
    state=state_next,
    prompt=prompt,
    delay=delay,
    prefix=prefix,
)
if next_chunk["ready"]:
    execute(next_chunk["actions"][next_chunk["execute_from"]:])
```

```bash
python examples/inference_rtc_infer.py \
  --ckpt "$CKPT" \
  --base_vlm "$BASE_VLM"
```

For RTC over WebSocket, start the server with `--rtc_protocol_version 2`. Protocol v2 provides session management, schema validation, and structured errors.

### Trained RTC

Use `posttrain.server.trained_rtc.load_policy` for a trained RTC checkpoint. The first call uses an empty prefix. On the next observation, `executed` is the number of actions already consumed from the previous chunk. Supply exactly the next `delay` queued actions. The returned chunk preserves those commands and starts the new body and gripper plan at `execute_from`.

```python
from posttrain.server.trained_rtc import load_policy

policy = load_policy(ckpt_path, device="cuda", base_vlm=base_vlm)
first = policy.infer(image=rgb, state=state_38, prompt=prompt)
if first["ready"]:
    delay = policy.delay_steps(first["latency_ms"] / 1000)
    prefix = None
    if delay <= policy.max_prefix_steps:
        prefix = policy.make_prefix(first["actions"], anchor=executed, delay=delay)
    result = policy.infer(image=rgb_next, state=state_next, prompt=prompt, delay=delay, prefix=prefix)
    if result["ready"]:
        execute(result["actions"][result["execute_from"]:])
```

If the delay exceeds the trained limit, the Python API starts a fresh chunk from step 0 and reports `delay_exceeds_trained_max`. Clear the previous queue before using that chunk. Run the two-call example with a trained checkpoint.

```bash
python examples/trained_rtc_infer.py --ckpt "$CKPT" --base_vlm "$BASE_VLM" --attn_implementation sdpa
```

For WebSocket v2, read `rtc.selected_mode` and `rtc.schema_id` from the first frame. Include its `model_instance_id`, a session ID (`session_id`), and a unique `request_id` on each RPC.

1. Send `reset` with `{"rtc_mode": "trained", "execution_mode": "async", "schema_id": "humanoid_abs38_v1"}`.
2. Add `rtc` to each `infer` payload with `version=2`, `mode="trained"`, `delay_steps=d`, and absolute `previous_actions` of shape `(d, 38)`. Start with `d=0` and an empty array. After the first ready result, use `1 <= d <= rtc.max_prefix_steps` and execute `actions[d:]`.
3. On overrun, reset with a new session ID and start empty. The wire protocol rejects oversized prefixes and guidance fields. Ordinary checkpoints use `inference` for VJP guidance. Either checkpoint supports a synchronous `off` session.

## 🧩 Extending the model or data pipeline

Backbones, action heads, and policies are registered in `posttrain/model/registry.py` and selected in the run configuration:

```python
from posttrain.model.registry import register_backbone

register_backbone("my_vlm", MyBackbone)
```

```yaml
framework:
  backbone_type: my_vlm
  action_head_type: flow_matching_dit
  policy_type: flow_matching_policy
```

Register custom training modules through `POSTTRAIN_PRELOAD_MODULES`, or import them before loading an inference policy.

To support another robot layout, define a configuration in `posttrain/data/robot.py`, add it to `ROBOT_TYPE_CONFIG_MAP` and `ROBOT_TYPE_TO_EMBODIMENT_TAG`, and select it with `datasets.vla_data.robot_type`.

## 🧪 Testing

Unit and contract tests do not require a GPU or model weights:

```bash
uv run pytest
# or
python -m pytest
```

For numerical regression against a known-good build:

```bash
python scripts/server_parity_check.py \
  --ckpt_path "$CKPT" \
  --base_vlm "$BASE_VLM" \
  --output reference.npz

python scripts/server_parity_check.py \
  --ckpt_path "$CKPT" \
  --base_vlm "$BASE_VLM" \
  --reference reference.npz
```

## 🙏 Acknowledgements

We thank the maintainers and contributors of [StarVLA](https://github.com/starVLA/starVLA), [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T), [LeRobot](https://github.com/huggingface/lerobot), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) for making their work publicly available.

## 📄 License

Unless otherwise noted, original contributions in this repository are licensed under the [Apache License 2.0](LICENSE). This repository also contains code derived from third-party projects under their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the per-file headers for details.

Model weights, datasets, and other external artifacts are not covered by this repository's code license. Review their respective terms before use.

## 📖 Citation

```bibtex
@misc{engineai2026awakenhiscalinghumanoidintelligence,
      title={Awaken-HI: Scaling Humanoid Intelligence with Whole-Body Human Experience},
      author={EngineAI and Shuiqi Cheng and Boren Jiang
          and Weilong Ju and Liyun Li and Xuanyi Li
          and Chujie Qin and Kai Wang and Kun Cheng
          and Haoyin Fan and Jiarong Feng and Jingbo Gong
          and Alan Liu and Shuixin Luo and Yang Wang
          and Yucheng Zhang and Zilong Zhang},
      year={2026},
      eprint={2611.26420},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.26420},
}
```
