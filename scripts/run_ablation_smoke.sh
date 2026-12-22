#!/usr/bin/env bash
set -euo pipefail

# 3-way smoke-test ablation on 6 tasks (3 WATCH + 3 GUIDE):
#   1. vanilla         (--latency-mode off --tts-mode off)
#   2. latency         (--latency-mode measured)
#   3. latency+speech  (--latency-mode measured --tts-mode estimated --barge-in)
#
# Usage (on a GPU node with vLLM serving and interactiveworld-assets/env.sh sourced):
#   ASSISTANT_URL=http://127.0.0.1:8000/v1 \
#   ASSISTANT_MODEL=Qwen/Qwen3.8-27B \
#   HUMAN_URL=http://127.0.0.1:8000/v1 \
#   HUMAN_MODEL=Qwen/Qwen3.8-27B \
#   ./scripts/run_ablation_smoke.sh [--dry-run]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/ablation_smoke_${STAMP}_${GIT_SHA}}"
ASSISTANT_PROVIDER="${ASSISTANT_PROVIDER:-openai-compatible}"
ASSISTANT_MODEL="${ASSISTANT_MODEL:-Qwen/Qwen3.8-27B}"
ASSISTANT_URL="${ASSISTANT_URL:-http://127.0.0.1:8000/v1}"
HUMAN_PROVIDER="${HUMAN_PROVIDER:-openai-compatible}"
HUMAN_MODEL="${HUMAN_MODEL:-Qwen/Qwen3.8-27B}"
HUMAN_URL="${HUMAN_URL:-http://127.0.0.1:8000/v1}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
TTS_MODE="${TTS_MODE:-estimated}"
VIDEO_MODE="${VIDEO_MODE:-$(command -v ffmpeg >/dev/null 2>&1 && echo failures || echo off)}"
EXTRA_ARGS=("$@")

TASKS=()
if [[ -n "${TASK_IDS:-}" ]]; then
  IFS=',' read -r -a _task_arr <<< "${TASK_IDS}"
  for _tid in "${_task_arr[@]}"; do
    [[ -n "${_tid}" ]] && TASKS+=(--task-id "${_tid}")
  done
else
  TASKS=(
    --task-id WATCH-34001
    --task-id WATCH-14014
    --task-id WATCH-103004
    --task-id GUIDE-14015
    --task-id GUIDE-14018
    --task-id GUIDE-109009
  )
fi
ARMS="${ARMS:-01_vanilla,02_latency,03_latency_tts_bargein}"

COMMON_ARGS=(
  --assistant-provider "${ASSISTANT_PROVIDER}"
  --assistant-model "${ASSISTANT_MODEL}"
  --assistant-base-url "${ASSISTANT_URL}"
  --human-provider "${HUMAN_PROVIDER}"
  --human-model "${HUMAN_MODEL}"
  --gpus "${GPU_ID}"
  --seed "${SEED}"
  --video "${VIDEO_MODE}"
  --skip-release-preflight
  "${TASKS[@]}"
)
if [[ "${HUMAN_PROVIDER}" == "openai-compatible" || "${HUMAN_PROVIDER}" == "http-json" ]]; then
  COMMON_ARGS+=(--human-base-url "${HUMAN_URL}")
else
  COMMON_ARGS+=(--human-tokens "${HUMAN_TOKENS:-2048}")
fi

run_arm() {
  local arm="$1"
  shift
  local out_dir="${OUT_ROOT}/${arm}"
  echo "=== [${arm}] git=${GIT_SHA} seed=${SEED} out=${out_dir} ==="
  local rc=0
  env -u CUDA_VISIBLE_DEVICES "${REPO_ROOT}/launch/interactiveworld.sh" \
    "${COMMON_ARGS[@]}" \
    --run-id "smoke_${STAMP}_${arm}" \
    --output-dir "${out_dir}" \
    "$@" \
    "${EXTRA_ARGS[@]}" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "WARN: [${arm}] exited ${rc} (continuing remaining arms)" >&2
  fi
}

mkdir -p "${OUT_ROOT}"
echo "git_commit=${GIT_SHA} seed=${SEED} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL}" \
  > "${OUT_ROOT}/run_metadata_${ARMS//,/_}.txt"

IFS=',' read -r -a _arm_arr <<< "${ARMS}"
for _arm in "${_arm_arr[@]}"; do
  case "${_arm}" in
    01_vanilla)
      run_arm "01_vanilla" --latency-mode off --tts-mode off
      ;;
    02_latency)
      run_arm "02_latency" --latency-mode measured --tts-mode off
      ;;
    03_latency_tts_bargein)
      run_arm "03_latency_tts_bargein" --latency-mode measured --tts-mode "${TTS_MODE}" --barge-in
      ;;
    03_full_duplex)
      run_arm "03_full_duplex" \
        --latency-mode measured \
        --tts-mode kokoro \
        --audio-tokenizer-mode whisper \
        --human-tts \
        --barge-in \
        --action-chunk-s 1.0 \
        --save-audio-dir "${OUT_ROOT}/03_full_duplex/audio"
      ;;
    *)
      echo "ERROR: unknown arm '${_arm}'" >&2
      exit 2
      ;;
  esac
done

echo "Done. Results in ${OUT_ROOT}"
