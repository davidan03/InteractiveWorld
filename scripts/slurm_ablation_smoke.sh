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

set +u
source ~/.bashrc >/dev/null 2>&1 || true
set -u

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
VLLM_ENV="${VLLM_ENV:-vllm}"
VLLM_ENV_DIR="/mmfs1/gscratch/krishna/dan29/conda/envs/${VLLM_ENV}"
if [[ ! -d "${VLLM_ENV_DIR}" ]]; then
  VLLM_ENV_DIR="/mmfs1/gscratch/cse/dan29/conda/envs/${VLLM_ENV}"
fi
VLLM_PYTHON="${VLLM_ENV_DIR}/bin/python"

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.72}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS-{\"enable_thinking\": false}}"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/ablation_smoke_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"

resolve_local_model_path() {
  local model_id="$1"
  if [[ -d "${model_id}" ]]; then
    echo "${model_id}"
    return 0
  fi
  local slug="models--${model_id//\//--}"
  local hub
  for hub in /mmfs1/gscratch/cse/dan29/hf/hub /mmfs1/gscratch/krishna/dan29/hf/hub; do
    local snap_dir="${hub}/${slug}/snapshots"
    if [[ -d "${snap_dir}" ]]; then
      local first
      first="$(ls -1 "${snap_dir}" 2>/dev/null | head -n 1 || true)"
      if [[ -n "${first}" && -f "${snap_dir}/${first}/config.json" ]]; then
        echo "${snap_dir}/${first}"
        return 0
      fi
    fi
  done
  echo "${model_id}"
}

MODEL_PATH="$(resolve_local_model_path "${MODEL}")"

export PATH="/mmfs1/gscratch/krishna/dan29/bin:/mmfs1/sw/miniforge3/25.9.1-0/bin:${PATH}"
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-900}"
LOCAL_CACHE_DIR="/tmp/iw_vllm_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "${LOCAL_CACHE_DIR}"
export XDG_CACHE_HOME="${LOCAL_CACHE_DIR}/xdg"
export VLLM_CACHE_ROOT="${LOCAL_CACHE_DIR}/vllm"
export TRITON_CACHE_DIR="${LOCAL_CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_CACHE_DIR}/inductor"
CACHE_ROOT="/mmfs1/gscratch/krishna/dan29/cache"
export ISAAC_SDF_CACHE_DIR="${ISAAC_SDF_CACHE_DIR:-${CACHE_ROOT}/sdf_v1}"
export INTERACTIVEWORLD_AUTOEXP_CACHE="${INTERACTIVEWORLD_AUTOEXP_CACHE:-${CACHE_ROOT}/autoexp_cache.json}"
export INTERACTIVEWORLD_GENERATED_LABEL_CACHE="${INTERACTIVEWORLD_GENERATED_LABEL_CACHE:-${CACHE_ROOT}/labels}"
if [[ -n "${API_BUDGET_USD:-}" ]]; then
  export INTERACTIVEWORLD_API_BUDGET_USD="${API_BUDGET_USD}"
fi
if [[ -n "${API_BUDGET_LEDGER:-}" ]]; then
  mkdir -p "$(dirname "${API_BUDGET_LEDGER}")"
  export INTERACTIVEWORLD_API_BUDGET_LEDGER="${API_BUDGET_LEDGER}"
fi
source "${ASSETS_ENV}"

ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
VLLM_ARGS=(
  --model "${MODEL_PATH}"
  --served-model-name "${MODEL}"
  --host 127.0.0.1
  --port "${PORT}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --max-model-len "${MAX_MODEL_LEN}"
)
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  VLLM_ARGS+=(--enforce-eager)
fi
if [[ -n "${CHAT_TEMPLATE_KWARGS}" ]]; then
  VLLM_ARGS+=(--default-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}")
fi
if [[ -n "${EXTRA_VLLM_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  VLLM_ARGS+=(${EXTRA_VLLM_ARGS})
fi

echo "=== Starting vLLM: model=${MODEL} path=${MODEL_PATH} env=${VLLM_ENV} util=${GPU_MEM_UTIL} max_len=${MAX_MODEL_LEN} port=${PORT} ==="
mkdir -p "${OUT_ROOT}"
VLLM_LOG="${OUT_ROOT}/vllm_server_${SLURM_JOB_ID:-local}.log"
LD_LIBRARY_PATH="${VLLM_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${VLLM_PYTHON}" -u -m vllm.entrypoints.openai.api_server \
  "${VLLM_ARGS[@]}" \
  > "${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

cleanup() {
  if kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" || true
  fi
}
trap cleanup EXIT

VLLM_READY=0
for i in $(seq 1 900); do
  if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM ready after $((i * 2))s"
    VLLM_READY=1
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited early. Tail of log:" >&2
    tail -n 60 "${VLLM_LOG}" >&2
    exit 1
  fi
  sleep 2
done
if [[ "${VLLM_READY}" -ne 1 ]]; then
  echo "ERROR: vLLM did not become ready within 1800s. Tail of log:" >&2
  tail -n 60 "${VLLM_LOG}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
OUT_ROOT="${OUT_ROOT}" \
ASSISTANT_MODEL="${MODEL}" \
ASSISTANT_URL="http://127.0.0.1:${PORT}/v1" \
HUMAN_PROVIDER="${HUMAN_PROVIDER:-openai-compatible}" \
HUMAN_MODEL="${HUMAN_MODEL:-${MODEL}}" \
HUMAN_URL="${HUMAN_URL:-http://127.0.0.1:${PORT}/v1}" \
GPU_ID=0 \
./scripts/run_ablation_smoke.sh

echo ""
echo "=== Ablation Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" "${OUT_ROOT}" --per-family --per-task | tee "${OUT_ROOT}/summary_${SLURM_JOB_ID:-local}.md"
