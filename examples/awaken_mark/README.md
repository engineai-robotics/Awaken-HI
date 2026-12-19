# Awaken-HI with Awaken-Mark

Fine-tune Awaken-HI on Awaken-Human-Sim and serve a synchronous T800 policy over WebSocket v2. Run the commands from the repository root in the same shell unless a step calls for a second terminal.

If you already have a trained checkpoint, [start the Policy Server](#start-the-policy-server). For π0.5, GR00T or another model, see [Using other policies with Awaken-Mark](#using-other-policies-with-awaken-mark). Local probes run without a simulator.

## 🛠️ Installation

### NVIDIA GPU

For the [CUDA 13 environment](../../README.md#uv), use a compatible NVIDIA driver and run the following commands. For other CUDA versions, follow the [pip instructions](../../README.md#pip).

```bash
uv sync --group dev
source .venv/bin/activate
```

For a single GPU, set `export GPUS_PER_NODE=1`. Skip the PPU settings below.

> With PyTorch 2.7.0 and CUDA 12.8, upgrading DeepSpeed from 0.17.5 to 0.17.6 resolved a `validate_nested_autocast` assertion.

### ZW810E PPU

Use a compatible vendor image with TurboX installed. Set these variables in the PPU job environment before launching training.

```bash
export TURBOX_MODE=all
export POSTTRAIN_PRELOAD_MODULES=turbox
export ENABLE_REPEAT_DATALOADER=0
export ENABLE_PIN_MEMORY=0
export ENABLE_GC=0
```

The [trainer](../../posttrain/train/train.py) imports the modules in `POSTTRAIN_PRELOAD_MODULES` before importing PyTorch. For other accelerators, check that the vendor runtime supports the CUDA APIs used by this model, bf16, Accelerate and DeepSpeed ZeRO-2.

## 📦 Checkpoint bundle

Download the full [Awaken-HI checkpoint](https://huggingface.co/EngineAI-Embodied/Awaken-HI) for initialization. Set `CHECKPOINT_PATH` to the local weight file and `BASE_VLM` to a local Qwen3-VL-2B-Instruct directory or the Hugging Face model ID `Qwen/Qwen3-VL-2B-Instruct`.

```bash
export BASE_VLM=/path/to/Qwen3-VL-2B-Instruct
export CHECKPOINT_PATH=/path/to/Awaken_HI-pretrain/checkpoints/model.pt
```

## 🗂️ Dataset preparation

### Select the dataset

Set `DATASET_PATH` to the extracted [Awaken-Human-Sim](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim) directory containing `meta/`, `data/` and `videos/`. The launcher selects the official training split automatically.

```bash
export DATASET_PATH=/path/to/Awaken-Human-Sim
```

For an optional integrity check, run `(cd "$DATASET_PATH" && sha256sum --quiet -c checksums.sha256)` before training. If you already have a writable training-only [LeRobot v2 directory](../../README.md#lerobot-dataset), you can point `DATASET_PATH` directly to it.

The loader uses the left RGB image, language instruction and current state at 30 Hz. For AV1 videos, use a PyAV build with AV1 decoding support. With the official dataset, continue to [Training parameters](#training-parameters).

### Splits and statistics

For a full release, `meta/splits.json` must contain nonempty `train` and `test` lists. Each integer episode ID in `meta/episodes.jsonl` must occur exactly once across both lists. Any split ranges in `meta/info.json` must agree with the manifest. Use normalization statistics computed on the training split only.

Training creates a directory under `$RUN_ROOT_DIR/.awaken_mark/` with filtered metadata and symbolic links to the training Parquet files and videos. Keep the source mounted at the same path and use an output filesystem that supports symbolic links. The source stays unchanged. The `--check` command uses a temporary directory.

For a training-only directory, keep held-out data outside the root. An optional `meta/splits.json` must list all episode IDs under `train` only. Both input formats use the same training directory for cache prewarming and training, with `episode_split_policy=null` to prevent a second split.

If needed, supply a JSON list of non-negative integer episode IDs in `meta/exclude_episodes.json` before computing statistics. A custom `CONFIG_YAML` with `datasets.vla_data.exclude_episodes_path` takes precedence. Use the same configuration for statistics and training. IDs refer to the current root. Never reapply release indices to a cleaned and renumbered dataset.

If your dataset already includes `meta/stats_local_root.json` for the selected training split, skip the following command. For a custom dataset with only `meta/stats.json`, point `DATASET_PATH` to a training-only directory and run this once before training.

```bash
python -m examples.awaken_mark.dataset "$DATASET_PATH" --compute-stats
```

This reads only training Parquet files and creates `meta/stats_local_root.json` without overwriting an existing file. The root reference is the current observation at the start of each non-overlapping 50-frame window. The last window uses its real frames without padding. The tool holds the state and action arrays in memory (about 470 MB per million frames). Recompute statistics in a fresh dataset directory if you change the demonstrations, split or exclusions.

New statistics include a SHA-256 digest of the selected training Parquet files. Preflight reads these files to verify the digest, including when episode lengths stay the same. Older statistics remain usable with their original checks. If the digest is absent, preflight cannot detect a replacement with identical episode IDs and lengths.

## 🏋️ Training

The [Awaken-Mark launcher](train.sh) uses [train.py](train.py) to validate the training split and pass overrides to [scripts/train.sh](../../scripts/train.sh). The example uses the following settings with the [shared configuration](../../configs/train_humanoid.yaml).

- 50-step action chunks at 30 Hz, covering the current frame and 49 future frames
- Absolute joint positions and yaw-aligned local root motion
- 224 × 224 images without augmentation
- bf16 and DeepSpeed ZeRO-2 with 2,000 warmup steps
- 40,000 optimizer steps with 4 samples per device
- No periodic evaluation or RTC

### Training parameters

Set `GPUS_PER_NODE` to the number of devices allocated per node. With the default batch size and one node, the global batch is 4 on one device and 32 on eight.

| Variable | Default | Description |
| :--- | ---: | :--- |
| `GPUS_PER_NODE` | `8` | Training processes per node |
| `PER_DEVICE_BATCH_SIZE` | `4` | Samples per device |
| `NUM_WORKERS` | `4` | DataLoader workers per training process |
| `MAX_TRAIN_STEPS` | `40000` | Number of optimizer steps |
| `ACTION_MODEL_LR` | `1e-4` | Action-model learning rate |
| `BACKBONE_LR` | `1e-5` | Qwen3-VL learning rate |
| `RUN_ROOT_DIR` | `./playground/Checkpoints` | Output directory for training runs |
| `RUN_ID` | `Awaken-Mark` | Run name within the output directory |

Run `bash examples/awaken_mark/train.sh --help` for command-line options.

### Check the training split

Set the output location and a fresh run ID. The launcher stops if it finds training artifacts from a previous run.

```bash
export RUN_ROOT_DIR="$PWD/playground/Checkpoints"
export RUN_ID=Awaken-Mark

bash examples/awaken_mark/train.sh --check
```

Compare the reported episode and frame counts with your training split after exclusions. This check validates the split, statistics and overrides. It does not load model weights or start training workers.

### Two-step smoke test

Choose one command. With FlashAttention 2, keep the device count set above and the default batch of 4 per device.

```bash
RUN_ID=Awaken-Mark-smoke MAX_TRAIN_STEPS=2 \
  bash examples/awaken_mark/train.sh --trainer.num_warmup_steps 0 --trainer.logging_frequency 1
```

For a single NVIDIA GPU without FlashAttention 2, use SDPA.

```bash
RUN_ID=Awaken-Mark-smoke GPUS_PER_NODE=1 PER_DEVICE_BATCH_SIZE=1 NUM_WORKERS=0 MAX_TRAIN_STEPS=2 \
  bash examples/awaken_mark/train.sh --trainer.num_warmup_steps 0 --trainer.logging_frequency 1 \
  --framework.qwenvl.attn_implementation sdpa
```

Check for finite losses, two optimizer updates and no skipped steps. In `$RUN_ROOT_DIR/Awaken-Mark-smoke/final_model/`, verify that `trainer_state.json` reports `global_step=2` and `pytorch_model.pt` is nonempty. Use a new run ID for each retry.

### Full training

The smoke test overrides apply only to that command. Start the full run in the same shell. If FlashAttention 2 is unavailable, append `--framework.qwenvl.attn_implementation sdpa` and set the batch size to fit your device.

```bash
bash examples/awaken_mark/train.sh
```

Keep the final weights, configuration and normalization statistics together for inference.

```text
$RUN_ROOT_DIR/$RUN_ID/
├── config.yaml
├── dataset_statistics.json
└── final_model/
    ├── pytorch_model.pt
    └── trainer_state.json
```

### Joint clipping

The example sets `datasets.vla_data.joint_no_clip=true`. The 29 continuous state and action joints keep q01/q99 scaling and can extrapolate beyond ±1. Root and hand normalization stay unchanged. The training config and [checkpoint exporter](../../scripts/export_checkpoint.py) preserve this setting for inference. Older checkpoints and the general training recipe default to clipping.

To train with clipping, append `--datasets.vla_data.joint_no_clip false` to the training command.

### Optional checkpoint export

The exporter keeps only the run settings needed for inference, including `joint_no_clip`, and copies the matching normalization statistics.

```bash
python scripts/export_checkpoint.py \
  --checkpoint "$RUN_ROOT_DIR/$RUN_ID/final_model/pytorch_model.pt" \
  --output ./Awaken-Mark-policy
```

To serve this export, pass `--checkpoint ./Awaken-Mark-policy/checkpoints/pytorch_model.pt` instead of `--run-dir`.

## ⚡ Inference

### Start the Policy Server

Use [examples.awaken_mark.serve](serve.py) for the T800 WebSocket v2 interface. The [general WebSocket server](../../posttrain/server/websocket_server.py) uses a different protocol. Awaken-HI needs no additional adapter or checkpoint export.

On the inference host, keep `config.yaml`, `dataset_statistics.json` and `final_model/pytorch_model.pt` together under the same run directory. Set `BASE_VLM` to the Qwen directory on this host and `RUN_ROOT_DIR` and `RUN_ID` to the run you want to serve. For the short run use `RUN_ID=Awaken-Mark-smoke`.

```bash
python -m examples.awaken_mark.serve --run-dir "$RUN_ROOT_DIR/$RUN_ID" --base-vlm "$BASE_VLM"
```

For intermediate or exported weights, pass `--checkpoint /path/to/run/checkpoints/model.pt` in place of `--run-dir`. The service uses SDPA and defaults to `--device cuda`. Wait for `Ready on ws://127.0.0.1:19300`. Check that the printed `joint_no_clip` matches the training run.

### Connect the evaluator

For a local check, run the probe in a second terminal. It sends one synthetic observation.

```bash
python -m examples.awaken_mark.client --uri ws://127.0.0.1:19300
```

For a remote evaluator, set `POLICY_HOST` to the inference host's private IP in both terminals. Restrict inbound access to the evaluator because this service has no authentication.

```bash
# Inference host
python -m examples.awaken_mark.serve --run-dir "$RUN_ROOT_DIR/$RUN_ID" --base-vlm "$BASE_VLM" \
  --host "${POLICY_HOST:?Set POLICY_HOST}" --port 19300

# Evaluator host
python -m examples.awaken_mark.client --uri "ws://${POLICY_HOST:?Set POLICY_HOST}:19300"
```

Expect `OK: (50, 38) float32, 30 Hz, unit quaternions and binary hands`. Use the same URI for the [seeded probe](#seeded-probe) and the simulator.

The probe checks the native 30 Hz clock, disabled RTC, joint order, coordinate conventions, response type and request ID. It validates a finite float32 action chunk of shape `(50, 38)`, unit quaternions and binary hands. It sends no commands to a robot. Omit the `rtc` field in requests to this synchronous server.

### Seeded probe

For a stochastic policy such as Awaken-HI, run the seeded check on an idle endpoint. Replace the URI with your adapter's address. The probe resets episode 0 with seeds 42, 1001 and 42, checks the first draw and the SHA-256 of each native action chunk, and requires only the two seed-42 predictions to match.

```bash
python -m examples.awaken_mark.client --uri ws://127.0.0.1:19300 --seeded
```

## 🧩 Policy adapters

### Using other policies with Awaken-Mark

You can train π0.5, GR00T or another policy on the same T800 demonstrations. Use your model's training framework, such as OpenPI for π0.5. The [training launcher](train.sh) and [inference server](serve.py) in this example target Awaken-HI. Load your own checkpoint in a policy adapter that exposes a T800 WebSocket v2 endpoint. You can run the [probe](client.py) in a separate environment.

### Map LeRobot data to T800 poses

Use the [training split and exclusions](#splits-and-statistics) from the release. Fit your policy's normalization statistics on the retained training episodes only. Preserve the 30 Hz timing and resolve each frame's `task_index` through `meta/tasks.jsonl`. Use the `video.head_left` camera from `meta/modality.json`. At evaluation time the policy receives one left RGB image, the instruction and the current robot pose.

Both `observation.state` and `action` use the [57D LeRobot layout](../../README.md#lerobot-dataset). The T800 interface uses 38 values in the following order. Slices are zero-based and exclude the upper bound.

| Field | LeRobot 57D | T800 38D |
| :--- | ---: | ---: |
| World root position (xyz, meters) | `50:53` | `0:3` |
| Unit root quaternion (wxyz) | `53:57` | `3:7` |
| Absolute joint positions (radians, model coordinates) | `0:29` | `7:36` |
| Left and right hands (0 open, 1 closed) | `48:50` | `36:38` |

```python
import numpy as np


def t800_pose(x: np.ndarray) -> np.ndarray:
    """Select absolute T800 pose fields from a raw LeRobot frame or sequence."""
    if x.shape[-1:] != (57,):
        raise ValueError("Expected a final dimension of 57")
    return np.concatenate((x[..., 50:57], x[..., :29], x[..., 48:50]), axis=-1)
```

This projection only selects and reorders fields. Check `meta/state_action_semantics.json` for the recorded action targets. Awaken-HI's internal 37D state, 40D action and joint clipping settings are model-specific.

Decode your predictions into absolute poses before sending them. Undo any normalization and reconstruct relative targets using the reference pose from the corresponding observation. Preserve the [joint order](protocol.py) and use model coordinates for right shoulder pitch. The Awaken-HI example converts hand values at or above 0.5 to closed.

### Implement and check the policy endpoint

If your Python policy can use [`connection_handler`](serve.py), wrap it with `reset(options)` and `predict_action(image=..., state=..., lang=...)`. Clear any cached action chunk on reset. Return `{"ready": True, "actions": poses}` from `predict_action` after decoding the model output to absolute T800 poses. For seeded requests, expose the PyTorch `device` used for sampling. Pass your adapter and its handshake metadata to `connection_handler`. The handler converts requests, serializes replies and tracks the inference index per connection.

For a standalone service, follow [protocol.py](protocol.py) for the `t800-simulation-v1` layout and [client.py](client.py) for the exchange. The server sends JSON text and receives binary MessagePack requests using the [NumPy encoding](../../posttrain/server/msgpack_numpy.py). Each request must include a nonempty string `request_id`. Omit `rtc` entirely.

1. **Connect.** Send v2 metadata with your model name and the identities of your own checkpoint, configuration and statistics. Declare `action_hz=30`, `native_action_hz=30`, `model_action_dt=1/30`, `action_horizon=50`, `temporal_adapter=null` and `rtc_mode="off"`. For the seeded probe, also declare `uses_policy_seed=true` and `reset_semantics="state_and_rng"`.
2. **Reset.** The client sends `reset` with an integer `seed` and a non-negative integer `episode_index` before each seeded episode. Clear the policy history, store the seed and restart the inference index at zero. Return `reset_result` with the seed. For every successful reply, set `ok=true` and echo `request_id` and any supplied `episode_index`.
3. **Infer.** Read `image` (a list containing one RGB `uint8[224,224,3]` array), `state` (`float32[38]`) and `lang` (a string). Seeded requests also carry `episode_index` and `model_action_dt`. Return an `inference_result` with all 50 native predictions in `data.actions` as finite `float32[50,38]` absolute poses with unit quaternions and binary hands.

For seeded inference, derive the random seed for each prediction as in [`Session._evaluate`](serve.py). Return `eval_trace` with `policy_seed`, `draw_seed`, `inference_index` and `reset` (true on the first prediction). Set both `action_sha256` and `native_action_sha256` to the SHA-256 of the C-contiguous, little-endian float32 action bytes before serialization.

Return all 50 predictions at the native 30 Hz rate. Do not resample on the server or pad a shorter prediction by repeating the last row.

For a stochastic endpoint that requires `reset` first, go directly to the [`--seeded` probe](#seeded-probe). The default probe sends `infer` immediately. For a deterministic policy, document that behavior and check repeatability after reset separately. Test a known pose as well, since matching shapes alone cannot establish correct joint order or coordinates.

## 🧪 Testing

Run these checks from the repository root in the training environment with the development dependencies and Ruff installed.

```bash
python -m pytest -q
ruff check --extend-select I examples/awaken_mark examples/__init__.py
ruff format --line-length 110 --check examples/awaken_mark examples/__init__.py
```

### Official Awaken-Mark evaluation

Use the local probes to check the policy interface with synthetic observations. Reserve held-out episodes for offline testing. Official closed-loop evaluation currently runs on the Awaken-Mark platform. We plan to open-source the platform in a future release. Follow its submission instructions for supported model packages and endpoint requirements.

## 📄 License

The example follows the repository [Apache-2.0 license](../../LICENSE). The shared code retains StarVLA's MIT attribution, the GR00T-derived data reader's notices and the MessagePack helpers' BSD terms. See [NOTICE](../../NOTICE) and [third-party notices](../../THIRD_PARTY_NOTICES.md). Model weights, datasets, Awaken-Mark and scene assets have separate distribution terms.
