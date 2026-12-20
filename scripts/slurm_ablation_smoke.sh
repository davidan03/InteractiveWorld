#!/usr/bin/env bash
#SBATCH --job-name=iw_ablation_smoke
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_ablation_%j.log

# Launches a local vLLM server + InteractiveWorld 3-way ablation smoke test
# (01_vanilla -> 02_latency -> 03_latency_tts_bargein) on a single 48GB GPU
# (vLLM ~36 GB + Isaac Sim worker ~4 GB).
#
# Submit with:
#   sbatch scripts/slurm_ablation_smoke.sh
# Override model/env:
#   MODEL=Qwen/Qwen3.8-27B VLLM_ENV=qwen38-serve sbatch --gres=gpu:a100:1 scripts/slurm_ablation_smoke.sh

set -euo pipefail

REPO_ROOT="/mmfs1/gscratch/krishna/dan29/interaction-models"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
VLLM_ENV="${VLLM_ENV:-vllm}"
VLLM_PYTHON="/mmfs1/gscratch/krishna/dan29/conda/envs/${VLLM_ENV}/bin/python"
if [[ ! -x "${VLLM_PYTHON}" ]]; then
  VLLM_PYTHON="/mmfs1/gscratch/cse/dan29/conda/envs/${VLLM_ENV}/bin/python"
fi

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.72}"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/ablation_smoke_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"

export PATH="/mmfs1/sw/miniforge3/25.9.1-0/bin:${PATH}"
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export PYTHONUNBUFFERED=1
source "${ASSETS_ENV}"

echo "=== Starting vLLM: model=${MODEL} env=${VLLM_ENV} util=${GPU_MEM_UTIL} port=${PORT} ==="
mkdir -p "${OUT_ROOT}"
"${VLLM_PYTHON}" -u -m vllm.entrypoints.openai.api_server \
  --model "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len 16384 \
  > "${OUT_ROOT}/vllm_server.log" 2>&1 &
VLLM_PID=$!

cleanup() {
  if kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" || true
  fi
}
trap cleanup EXIT

VLLM_READY=0
for i in $(seq 1 300); do
  if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM ready after $((i * 2))s"
    VLLM_READY=1
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited early. Tail of log:" >&2
    tail -n 60 "${OUT_ROOT}/vllm_server.log" >&2
    exit 1
  fi
  sleep 2
done
if [[ "${VLLM_READY}" -ne 1 ]]; then
  echo "ERROR: vLLM did not become ready within 600s. Tail of log:" >&2
  tail -n 60 "${OUT_ROOT}/vllm_server.log" >&2
  exit 1
fi

cd "${REPO_ROOT}"
OUT_ROOT="${OUT_ROOT}" \
ASSISTANT_MODEL="${MODEL}" \
ASSISTANT_URL="http://127.0.0.1:${PORT}/v1" \
HUMAN_MODEL="${MODEL}" \
HUMAN_URL="http://127.0.0.1:${PORT}/v1" \
GPU_ID=0 \
./scripts/run_ablation_smoke.sh

echo ""
echo "=== Ablation Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" "${OUT_ROOT}" | tee "${OUT_ROOT}/summary.md"
