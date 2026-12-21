#!/usr/bin/env bash
#SBATCH --job-name=iw_mode2_preflight
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|l40|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_mode2_preflight_%j.log

# Single-task GPU preflight for Mode 2 (Embodied Interruptible Assistant) using
# OpenAI models (no local vLLM required), Kokoro TTS, Whisper ASR, barge-in,
# 1.0s walk chunking, and TPV supervisor camera routing.

set -euo pipefail

set +u
source ~/.bashrc >/dev/null 2>&1 || true
set -u
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is unset after sourcing ~/.bashrc" >&2
  exit 1
fi

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

ASSISTANT_MODEL="${ASSISTANT_MODEL:-gpt-6-luna}"
HUMAN_MODEL="${HUMAN_MODEL:-gpt-6-luna}"
TASK_IDS="${TASK_IDS:-WATCH-103004}"
PERSONA="${PERSONA:-speed_demon}"
SUPERVISOR_VIEW="${SUPERVISOR_VIEW:-tpv}"
ACTION_CHUNK_S="${ACTION_CHUNK_S:-1.0}"
VIDEO_MODE="${VIDEO_MODE:-all}"
SEED="${SEED:-0}"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/mode2_preflight_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"
EXTRA_ARGS=("$@")

export PATH="/mmfs1/gscratch/krishna/dan29/bin:/mmfs1/sw/miniforge3/25.9.1-0/bin:${PATH}"
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export FASTER_WHISPER_CACHE="${FASTER_WHISPER_CACHE:-/mmfs1/gscratch/krishna/dan29/hf/faster-whisper}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export PYTHONUNBUFFERED=1
export INTERACTIVEWORLD_API_BUDGET_USD="${API_BUDGET_USD:-2.00}"
if [[ -n "${API_BUDGET_LEDGER:-}" ]]; then
  mkdir -p "$(dirname "${API_BUDGET_LEDGER}")"
  export INTERACTIVEWORLD_API_BUDGET_LEDGER="${API_BUDGET_LEDGER}"
fi
LOCAL_CACHE_DIR="/tmp/iw_mode2_cache_${SLURM_JOB_ID:-$$}"
CACHE_ROOT="/mmfs1/gscratch/krishna/dan29/cache"
GPU_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' | tr '.' '_' || true)"
if [[ -n "${GPU_ARCH}" ]]; then
  export WARP_CACHE_DIR="${WARP_CACHE_DIR:-${CACHE_ROOT}/warp/sm_${GPU_ARCH}}"
else
  export WARP_CACHE_DIR="${WARP_CACHE_DIR:-${LOCAL_CACHE_DIR}/warp}"
fi
export ISAAC_SDF_CACHE_DIR="${ISAAC_SDF_CACHE_DIR:-${CACHE_ROOT}/sdf_v1}"
export INTERACTIVEWORLD_AUTOEXP_CACHE="${INTERACTIVEWORLD_AUTOEXP_CACHE:-${CACHE_ROOT}/autoexp_cache.json}"
export INTERACTIVEWORLD_GENERATED_LABEL_CACHE="${INTERACTIVEWORLD_GENERATED_LABEL_CACHE:-${CACHE_ROOT}/labels}"
export INTERACTIVEWORLD_AUDIO_DEVICE="${INTERACTIVEWORLD_AUDIO_DEVICE:-auto}"
mkdir -p "${LOCAL_CACHE_DIR}/xdg" "${WARP_CACHE_DIR}" "${ISAAC_SDF_CACHE_DIR}" "${INTERACTIVEWORLD_GENERATED_LABEL_CACHE}" "$(dirname "${INTERACTIVEWORLD_AUTOEXP_CACHE}")"
export XDG_CACHE_HOME="${LOCAL_CACHE_DIR}/xdg"
source "${ASSETS_ENV}"

TASKS=()
IFS=',' read -r -a _task_arr <<< "${TASK_IDS}"
for _tid in "${_task_arr[@]}"; do
  [[ -n "${_tid}" ]] && TASKS+=(--task-id "${_tid}")
done

ARM="01_mode2_embodied"
OUT_DIR="${OUT_ROOT}/${ARM}"
mkdir -p "${OUT_ROOT}"
echo "git_commit=${GIT_SHA} role_mode=embodied_assistant supervisor_view=${SUPERVISOR_VIEW} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL} persona=${PERSONA} chunk=${ACTION_CHUNK_S} seed=${SEED} tasks=${TASK_IDS} video=${VIDEO_MODE}" \
  > "${OUT_ROOT}/run_metadata_${SLURM_JOB_ID:-local}.txt"

echo "=== [${ARM}] git=${GIT_SHA} view=${SUPERVISOR_VIEW} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL} persona=${PERSONA} chunk=${ACTION_CHUNK_S} seed=${SEED} out=${OUT_DIR} ==="
cd "${REPO_ROOT}"
RC=0
env -u CUDA_VISIBLE_DEVICES "${REPO_ROOT}/launch/interactiveworld.sh" \
  --assistant-provider openai \
  --assistant-model "${ASSISTANT_MODEL}" \
  --assistant-tokens 0 \
  --human-provider openai \
  --human-model "${HUMAN_MODEL}" \
  --human-tokens 2048 \
  --role-mode embodied_assistant \
  --supervisor-view "${SUPERVISOR_VIEW}" \
  --latency-mode measured \
  --tts-mode kokoro \
  --audio-tokenizer-mode whisper \
  --human-tts \
  --barge-in \
  --action-chunk-s "${ACTION_CHUNK_S}" \
  --human-persona "${PERSONA}" \
  --save-audio-dir "${OUT_DIR}/audio" \
  --gpus 0 \
  --seed "${SEED}" \
  --video "${VIDEO_MODE}" \
  --skip-release-preflight \
  --run-id "mode2_preflight_${STAMP}_${ARM}" \
  --output-dir "${OUT_DIR}" \
  "${TASKS[@]}" \
  "${EXTRA_ARGS[@]}" || RC=$?

echo ""
echo "=== Mode 2 Preflight Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" \
  "${OUT_ROOT}" --per-family --per-task | tee "${OUT_ROOT}/summary_${SLURM_JOB_ID:-local}.md"
exit "${RC}"
