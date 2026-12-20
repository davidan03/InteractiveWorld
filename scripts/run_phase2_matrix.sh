#!/usr/bin/env bash
set -euo pipefail

# Build a balanced task list by assigned_family from benchmark/tasks/manifest.json
# and launch a Phase 2 ablation job (fast vs slow model, or thinking vs non-thinking)
# using scripts/slurm_ablation_smoke.sh.
#
# Examples:
#   ./scripts/run_phase2_matrix.sh --dry-run
#   MODEL=Qwen/Qwen3.5-4B FAMILIES=Prevention,Guidance TASKS_PER_FAMILY=5 ./scripts/run_phase2_matrix.sh
#   MODEL=Qwen/Qwen3.5-9B ENABLE_THINKING=1 FAMILIES=Prevention,Guidance TASKS_PER_FAMILY=5 ./scripts/run_phase2_matrix.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/mmfs1/sw/miniforge3/25.9.1-0/bin/python3}"

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
FAMILIES="${FAMILIES:-Prevention,Guidance}"
TASKS_PER_FAMILY="${TASKS_PER_FAMILY:-5}"
ARMS="${ARMS:-01_vanilla,02_latency,03_latency_tts_bargein}"
ENABLE_THINKING="${ENABLE_THINKING:-0}"
ACCOUNT="${ACCOUNT:-krishna}"
PARTITION="${PARTITION:-ckpt-all}"
GRES="${GRES:-gpu:1}"
CONSTRAINT="${CONSTRAINT:-l40s|l40|a40}"
TIME_LIMIT="${TIME_LIMIT:-03:00:00}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
VIDEO_MODE="${VIDEO_MODE:-failures}"
DRY_RUN=0

for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  fi
done

TASK_IDS="$("${PYTHON_BIN}" -c "
import json
from collections import defaultdict
with open('${REPO_ROOT}/benchmark/tasks/manifest.json') as f:
    tasks = json.load(f)['tasks']
by_fam = defaultdict(list)
for t in tasks:
    by_fam[t['assigned_family']].append(t['task_id'])
fams = [x.strip() for x in '${FAMILIES}'.split(',') if x.strip()]
k = int('${TASKS_PER_FAMILY}')
picked = []
for fam in fams:
    if fam not in by_fam:
        raise SystemExit(f'Unknown family: {fam}. Valid: {sorted(by_fam)}')
    picked.extend(by_fam[fam][:k])
print(','.join(picked))
")"

MODEL_TAG="$(echo "${MODEL##*/}" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-')"
THINK_TAG="nothink"
CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
EXTRA_VLLM_ARGS=""
if [[ "${ENABLE_THINKING}" == "1" ]]; then
  THINK_TAG="think"
  CHAT_TEMPLATE_KWARGS='{"enable_thinking": true}'
  EXTRA_VLLM_ARGS="--reasoning-parser qwen3"
fi

JOB_NAME="iw_p2_${MODEL_TAG}_${THINK_TAG}"
SBATCH_CMD=(
  sbatch
  --job-name="${JOB_NAME}"
  --account="${ACCOUNT}"
  --partition="${PARTITION}"
  --gres="${GRES}"
  --time="${TIME_LIMIT}"
)
if [[ -n "${CONSTRAINT}" ]]; then
  SBATCH_CMD+=(--constraint="${CONSTRAINT}")
fi
SBATCH_CMD+=("${REPO_ROOT}/scripts/slurm_ablation_smoke.sh")

echo "Phase 2 config:"
echo "  MODEL=${MODEL} (${THINK_TAG})"
echo "  FAMILIES=${FAMILIES} (${TASKS_PER_FAMILY}/family -> ${TASK_IDS})"
echo "  ARMS=${ARMS} VIDEO_MODE=${VIDEO_MODE}"
echo "  CMD=${SBATCH_CMD[*]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

MODEL="${MODEL}" \
TASK_IDS="${TASK_IDS}" \
ARMS="${ARMS}" \
GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
VIDEO_MODE="${VIDEO_MODE}" \
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS}" \
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS}" \
  "${SBATCH_CMD[@]}"
