#!/usr/bin/env bash
# Humanoid VLA flow-matching post-training (ZeRO-2, bf16).
#
# Default recipe: per-device batch 16, 30k steps, full checkpoint load,
# action head LR 1e-4, Qwen3-VL backbone LR 1e-5. The train split holds out
# episode_index % 1000 == 0. Test eval is off; the trainer still runs the
# fallback eval every 2000 successful steps.
#
#   export BASE_VLM=... DATASET_PATH=... CHECKPOINT_PATH=...
#   GPUS_PER_NODE=8 bash scripts/train.sh [--extra.config value ...]
#
# Multi-node: set NUM_MACHINES, MACHINE_RANK, MASTER_ADDR and MASTER_PORT on
# every node. Extra arguments are forwarded to posttrain/train/train.py as
# config overrides.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
MACHINE_RANK=${MACHINE_RANK:-0}
NUM_MACHINES=${NUM_MACHINES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NUM_PROCESSES=$((NUM_MACHINES * GPUS_PER_NODE))

CONFIG_YAML=${CONFIG_YAML:-./configs/train_humanoid.yaml}
config_args=(--config_yaml "${CONFIG_YAML}")
if [[ "${RTC_TRAINING:-0}" == "1" || -n "${RTC_CONFIG_YAML:-}" ]]; then
  config_args+=(--rtc_config_yaml "${RTC_CONFIG_YAML:-./configs/rtc_humanoid.yaml}")
  RUN_ID=${RUN_ID:-humanoid-vla-posttrain-rtc}
else
  RUN_ID=${RUN_ID:-humanoid-vla-posttrain}
fi
BASE_VLM=${BASE_VLM:-}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-}
DATASET_PATH=${DATASET_PATH:-}
ROBOT_TYPE=${ROBOT_TYPE:-humanoid_local_root}
ACTION_CHUNK_SIZE=${ACTION_CHUNK_SIZE:-50}
DATA_MIX=${DATA_MIX:-}
EXCLUDE_BAD_EPISODES=${EXCLUDE_BAD_EPISODES:-true}
RUN_ROOT_DIR=${RUN_ROOT_DIR:-./playground/Checkpoints}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-4}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-30000}
ACTION_MODEL_LR=${ACTION_MODEL_LR:-1.0e-04}
BACKBONE_LR=${BACKBONE_LR:-1.0e-05}
ADALN_SCALE_TANH_MAX=${ADALN_SCALE_TANH_MAX:-1.0}
ADALN_SHIFT_TANH_MAX=${ADALN_SHIFT_TANH_MAX:-1.0}
# JSON list of dataset upsample rules; see README. Default is no repeats.
SAMPLING_REPEAT_RULES=${SAMPLING_REPEAT_RULES:-'[]'}
WANDB_PROJECT=${WANDB_PROJECT:-vla-posttrain}

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-7200}

if [[ -z "${BASE_VLM}" ]]; then
  echo "BASE_VLM is required (Qwen3-VL weight directory)" >&2
  exit 1
fi
if [[ -z "${DATASET_PATH}" ]]; then
  echo "DATASET_PATH is required" >&2
  exit 1
fi
if [[ -z "${CHECKPOINT_PATH}" ]]; then
  echo "CHECKPOINT_PATH is required" >&2
  exit 1
fi

SPLIT_SETTINGS=$(python scripts/resolve_split_settings.py \
  --config "${CONFIG_YAML}" --prewarm-val-stride "${PREWARM_VAL_STRIDE:-}" -- "$@")
mapfile -t SPLIT_SETTING_FIELDS <<< "${SPLIT_SETTINGS}"
EPISODE_SPLIT_POLICY=${SPLIT_SETTING_FIELDS[0]}
VAL_STRIDE=${SPLIT_SETTING_FIELDS[1]}

# Default on: require a known local_root stats provenance method. Set to 0
# only when intentionally accepting an unmarked or unrecognized stats producer.
REQUIRE_EXACT_STATS=${REQUIRE_EXACT_STATS:-1}
python scripts/preflight.py \
  --checkpoint "${CHECKPOINT_PATH}" \
  --dataset-path "${DATASET_PATH}" \
  --action-chunk-size "${ACTION_CHUNK_SIZE}" \
  --base-vlm "${BASE_VLM}" \
  --require-exact-stats "${REQUIRE_EXACT_STATS}" \
  --robot-type "${ROBOT_TYPE}"

echo "NUM_MACHINES=${NUM_MACHINES}  GPUS_PER_NODE=${GPUS_PER_NODE}  NUM_PROCESSES=${NUM_PROCESSES}"
echo "GLOBAL_BATCH_SIZE=$((NUM_PROCESSES * PER_DEVICE_BATCH_SIZE))"
echo "DATASET_PATH=${DATASET_PATH}  ROBOT_TYPE=${ROBOT_TYPE}  ACTION_CHUNK_SIZE=${ACTION_CHUNK_SIZE}"
echo "SAMPLING_REPEAT_RULES=${SAMPLING_REPEAT_RULES}"
echo "EPISODE_SPLIT_POLICY=${EPISODE_SPLIT_POLICY}  VAL_STRIDE=${VAL_STRIDE}"
echo "RUN_ID=${RUN_ID}  WANDB_MODE=${WANDB_MODE}  REQUIRE_EXACT_STATS=${REQUIRE_EXACT_STATS}"

# Optional: build each component's step-index cache before the GPUs start.
# Node 0 builds the caches; on multi-node runs the other nodes wait for a
# marker file under the dataset's meta/ directory.
PREWARM_STEPS_CACHE=${PREWARM_STEPS_CACHE:-1}
if [[ "${PREWARM_STEPS_CACHE}" == "1" ]]; then
  if [[ "${EPISODE_SPLIT_POLICY}" == "null" ]]; then
    PREWARM_SPLITS=${PREWARM_SPLITS:-train}
  else
    PREWARM_SPLITS=${PREWARM_SPLITS:-train,test}
  fi
  PREWARM_TIMEOUT=${PREWARM_TIMEOUT:-1800}
  PREWARM_MARKER_DIR="${DATASET_PATH}/meta"
  PREWARM_MARKER="${PREWARM_MARKER_DIR}/.prewarm_steps_${RUN_ID}.done"
  if [[ "${MACHINE_RANK}" == "0" ]]; then
    echo "[prewarm] warming compact step caches (splits=${PREWARM_SPLITS}, policy=${EPISODE_SPLIT_POLICY}, val_stride=${VAL_STRIDE})"
    python scripts/prewarm_step_cache.py \
      --dataset-path "${DATASET_PATH}" \
      --robot-type "${ROBOT_TYPE}" \
      --splits "${PREWARM_SPLITS}" \
      --episode-split-policy "${EPISODE_SPLIT_POLICY}" \
      --val-stride "${VAL_STRIDE}" \
      --exclude-bad-episodes "${EXCLUDE_BAD_EPISODES}"
    if [[ "${NUM_MACHINES}" -gt 1 ]]; then
      mkdir -p "${PREWARM_MARKER_DIR}"
      date +%s > "${PREWARM_MARKER}"
    fi
  else
    echo "[prewarm] node${MACHINE_RANK} waiting (<=${PREWARM_TIMEOUT}s) for ${PREWARM_MARKER}"
    waited=0
    while [[ ! -f "${PREWARM_MARKER}" ]]; do
      sleep 5
      waited=$((waited + 5))
      if [[ ${waited} -ge ${PREWARM_TIMEOUT} ]]; then
        echo "[prewarm] WARNING: node${MACHINE_RANK} timed out after ${waited}s" >&2
        break
      fi
    done
  fi
fi

accelerate launch \
  --config_file configs/deepspeed_zero2.yaml \
  --num_machines "${NUM_MACHINES}" \
  --num_processes "${NUM_PROCESSES}" \
  --machine_rank "${MACHINE_RANK}" \
  --main_process_ip "${MASTER_ADDR}" \
  --main_process_port "${MASTER_PORT}" \
  "${TRAIN_ENTRYPOINT:-posttrain/train/train.py}" \
  "${config_args[@]}" \
  --framework.qwenvl.base_vlm "${BASE_VLM}" \
  --datasets.vla_data.dataset_path "${DATASET_PATH}" \
  --datasets.vla_data.robot_type "${ROBOT_TYPE}" \
  --datasets.vla_data.trust_metadata_language true \
  --datasets.vla_data.exclude_bad_episodes "${EXCLUDE_BAD_EPISODES}" \
  --datasets.vla_data.data_mix "${DATA_MIX}" \
  --datasets.vla_data.stats_profile local_root \
  --datasets.vla_data.use_unified_stats true \
  --datasets.vla_data.action_chunk_size "${ACTION_CHUNK_SIZE}" \
  --datasets.vla_data.include_state true \
  --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --datasets.vla_data.num_workers "${NUM_WORKERS}" \
  --datasets.vla_data.sampling_repeat_rules "${SAMPLING_REPEAT_RULES}" \
  --trainer.pretrained_checkpoint "${CHECKPOINT_PATH}" \
  --trainer.reload_modules "" \
  --trainer.freeze_modules "" \
  --trainer.gradient_accumulation_steps 1 \
  --trainer.max_train_steps "${MAX_TRAIN_STEPS}" \
  --trainer.num_warmup_steps 2000 \
  --trainer.save_interval 15000 \
  --trainer.eval_interval 2000 \
  --trainer.eval_num_batches 1 \
  --trainer.eval_per_device_batch_size 1 \
  --trainer.eval_enable_test_set false \
  --trainer.logging_frequency 200 \
  --trainer.learning_rate.base "${ACTION_MODEL_LR}" \
  --trainer.learning_rate.qwen_vl_interface "${BACKBONE_LR}" \
  --trainer.learning_rate.action_model "${ACTION_MODEL_LR}" \
  --trainer.scheduler_specific_kwargs.min_lr 1.0e-06 \
  --trainer.skip_nonfinite_loss true \
  --framework.action_model.action_dim 40 \
  --framework.action_model.state_dim 37 \
  --framework.action_model.action_horizon "${ACTION_CHUNK_SIZE}" \
  --framework.action_model.diffusion_model_cfg.adaln_scale_tanh_max "${ADALN_SCALE_TANH_MAX}" \
  --framework.action_model.diffusion_model_cfg.adaln_shift_tanh_max "${ADALN_SHIFT_TANH_MAX}" \
  --run_root_dir "${RUN_ROOT_DIR}" \
  --run_id "${RUN_ID}" \
  --wandb_project "${WANDB_PROJECT}" \
  "$@" \
  --datasets.vla_data.episode_split_policy "${EPISODE_SPLIT_POLICY}" \
  --datasets.vla_data.val_stride "${VAL_STRIDE}"
