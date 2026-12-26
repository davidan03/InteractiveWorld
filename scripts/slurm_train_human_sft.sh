#!/usr/bin/env bash
#SBATCH --job-name=iw_human_sft
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:2
#SBATCH --constraint=h200|a100|l40s|a40
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_human_sft_%j.log

# LoRA-SFT distills gpt-6.2-sol Human traces into a local Qwen3.5 VLM using
# LLaMA-Factory (qwen3_5 template, enable_thinking=false), then exports a
# standalone merged checkpoint for direct vLLM serving.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/mmfs1/gscratch/krishna/dan29/interaction-models}"
LF_BIN="/mmfs1/gscratch/krishna/dan29/conda/envs/llamafactory/bin"
export CUDA_HOME="${CUDA_HOME:-/mmfs1/sw/cuda/13.4.2}"
export PATH="${LF_BIN}:${CUDA_HOME}/bin:/mmfs1/gscratch/krishna/dan29/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export DS_SKIP_CUDA_CHECK=1
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="${IW_TMPDIR:-/tmp}"

MODEL_PATH="${MODEL_PATH:?MODEL_PATH must point to local HF snapshot dir}"
DATASET_DIR="${DATASET_DIR:?DATASET_DIR must point to directory containing dataset_info.json}"
TRAIN_DATASET="${TRAIN_DATASET:-human_sft_train}"
EVAL_DATASET="${EVAL_DATASET:-human_sft_val_in_dist}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR must be set on gscratch}"
MERGED_DIR="${MERGED_DIR:-${OUTPUT_DIR}_merged}"

FINETUNING_TYPE="${FINETUNING_TYPE:-lora}"
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
FREEZE_VISION_TOWER="${FREEZE_VISION_TOWER:-true}"
FREEZE_PROJECTOR="${FREEZE_PROJECTOR:-false}"
LR="${LR:-1.0e-4}"
OPTIM="${OPTIM:-adamw_torch}"
EPOCHS="${EPOCHS:-${NUM_EPOCHS:-2.0}}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
PER_DEV_BS="${PER_DEV_BS:-${PER_DEVICE_BS:-1}}"
CUTOFF_LEN="${CUTOFF_LEN:-12288}"
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-262144}"
EVAL_STEPS="${EVAL_STEPS:-100}"
EVAL_STRATEGY="${EVAL_STRATEGY:-steps}"
LOAD_BEST_MODEL_AT_END="${LOAD_BEST_MODEL_AT_END:-auto}"
SAVE_STEPS="${SAVE_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-4}"
PRECISION="${PRECISION:-bf16}"
FLASH_ATTN="${FLASH_ATTN:-auto}"
DEEPSPEED_CFG="${DEEPSPEED_CFG:-}"
ADAPTER_PATH="${ADAPTER_PATH:-}"

if [[ "${EVAL_STRATEGY}" == "no" ]]; then
  EVAL_DATASET_YAML=""
  EVAL_YAML="eval_strategy: \"no\""
  LOAD_BEST_YAML="load_best_model_at_end: false"
else
  EVAL_DATASET_YAML="eval_dataset: ${EVAL_DATASET}"
  EVAL_YAML="eval_steps: ${EVAL_STEPS}
eval_strategy: ${EVAL_STRATEGY}"
  if [[ "${LOAD_BEST_MODEL_AT_END}" == "false" ]]; then
    LOAD_BEST_YAML="load_best_model_at_end: false"
  elif [[ "${LOAD_BEST_MODEL_AT_END}" == "true" ]] || (( SAVE_STEPS % EVAL_STEPS == 0 )); then
    LOAD_BEST_YAML="load_best_model_at_end: true
metric_for_best_model: eval_loss
greater_is_better: false"
  else
    LOAD_BEST_YAML="load_best_model_at_end: false"
  fi
fi

if [[ "${FINETUNING_TYPE}" == "full" ]]; then
  METHOD_YAML="finetuning_type: full
freeze_vision_tower: ${FREEZE_VISION_TOWER}
freeze_multi_modal_projector: ${FREEZE_PROJECTOR}"
else
  METHOD_YAML="finetuning_type: lora
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.05
lora_target: all
freeze_vision_tower: ${FREEZE_VISION_TOWER}
freeze_multi_modal_projector: ${FREEZE_PROJECTOR}"
fi

ADAPTER_YAML=""
if [[ -n "${ADAPTER_PATH}" && "${FINETUNING_TYPE}" != "full" ]]; then
  ADAPTER_YAML="adapter_name_or_path: ${ADAPTER_PATH}"
fi
RESUME_YAML=""
if [[ "${AUTO_RESUME:-1}" == "1" ]] && compgen -G "${OUTPUT_DIR}/checkpoint-*" >/dev/null 2>&1; then
  RESUME_YAML="resume_from_checkpoint: true"
fi

if [[ "${PRECISION}" == "fp16" ]]; then
  PREC_YAML="fp16: true"
else
  PREC_YAML="bf16: true"
fi
DS_YAML=""
if [[ -n "${DEEPSPEED_CFG}" ]]; then
  DS_YAML="deepspeed: ${DEEPSPEED_CFG}"
fi

mkdir -p "${OUTPUT_DIR}"
TRAIN_YAML="${OUTPUT_DIR}/train_sft.yaml"
EXPORT_YAML="${OUTPUT_DIR}/export_merged.yaml"

cat > "${TRAIN_YAML}" <<EOF
### model
model_name_or_path: ${MODEL_PATH}
${ADAPTER_YAML}
trust_remote_code: true
image_max_pixels: ${IMAGE_MAX_PIXELS}
video_max_pixels: 65536
flash_attn: ${FLASH_ATTN}

### method
stage: sft
do_train: true
${METHOD_YAML}

### dataset
dataset_dir: ${DATASET_DIR}
dataset: ${TRAIN_DATASET}
${EVAL_DATASET_YAML}
template: qwen3_5
enable_thinking: false
cutoff_len: ${CUTOFF_LEN}
overwrite_cache: true
preprocessing_num_workers: 8
dataloader_num_workers: 4

### output
output_dir: ${OUTPUT_DIR}
logging_steps: 10
save_steps: ${SAVE_STEPS}
${EVAL_YAML}
save_strategy: steps
save_total_limit: ${SAVE_TOTAL_LIMIT}
${LOAD_BEST_YAML}
${RESUME_YAML}
plot_loss: false
overwrite_output_dir: true
report_to: none

### train
per_device_train_batch_size: ${PER_DEV_BS}
per_device_eval_batch_size: 1
gradient_accumulation_steps: ${GRAD_ACCUM}
learning_rate: ${LR}
optim: ${OPTIM}
num_train_epochs: ${EPOCHS}
lr_scheduler_type: cosine
warmup_ratio: 0.05
${PREC_YAML}
${DS_YAML}
gradient_checkpointing: true
ddp_timeout: 180000000
seed: 42
EOF

echo "=== Starting LLaMA-Factory ${FINETUNING_TYPE}-SFT ==="
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' '; ')"
echo "MODEL_PATH=${MODEL_PATH}"
echo "DATASET_DIR=${DATASET_DIR}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

NGPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')"
MASTER_PORT="$(( 29500 + (${SLURM_JOB_ID:-$$} % 20000) ))"
echo "NGPUS=${NGPUS} MASTER_PORT=${MASTER_PORT} PRECISION=${PRECISION} EPOCHS=${EPOCHS}"
if [[ "${NGPUS}" -gt 1 ]]; then
  "${LF_BIN}/torchrun" \
    --nnodes 1 \
    --node_rank 0 \
    --nproc_per_node "${NGPUS}" \
    --master_addr 127.0.0.1 \
    --master_port "${MASTER_PORT}" \
    "${REPO_ROOT}/scripts/run_lf_train.py" "${TRAIN_YAML}"
else
  "${LF_BIN}/python" "${REPO_ROOT}/scripts/run_lf_train.py" "${TRAIN_YAML}"
fi

if [[ "${FINETUNING_TYPE}" == "full" ]]; then
  echo "=== DONE: full-FT checkpoints saved directly under ${OUTPUT_DIR} ==="
  exit 0
fi

echo "=== Merging LoRA adapter -> ${MERGED_DIR} ==="
mkdir -p "${MERGED_DIR}"
cat > "${EXPORT_YAML}" <<EOF
model_name_or_path: ${MODEL_PATH}
adapter_name_or_path: ${OUTPUT_DIR}
template: qwen3_5
finetuning_type: lora
trust_remote_code: true
export_dir: ${MERGED_DIR}
export_size: 5
export_device: auto
export_legacy_format: false
EOF

"${LF_BIN}/llamafactory-cli" export "${EXPORT_YAML}"
echo "=== DONE: merged model saved at ${MERGED_DIR} ==="
