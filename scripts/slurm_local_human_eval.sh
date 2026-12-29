#!/usr/bin/env bash
#SBATCH --job-name=iw_local_human
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|l40|a40
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_local_human_%j.log

# Evaluates a local vLLM-served Human policy (zero-shot or LoRA-SFT Qwen3.5)
# on GPU 1 alongside Isaac Sim on GPU 0. Supports both $0 oracle-verbal and
# hosted OpenAI frontier Assistants (gpt-6.2-sol, gpt-4.1-mini, gpt-6-luna).

set -euo pipefail

set +u
source ~/.bashrc >/dev/null 2>&1 || true
set -u
export TMPDIR="${IW_TMPDIR:-/tmp}"

REPO_ROOT="${REPO_ROOT:-/mmfs1/gscratch/krishna/dan29/interaction-models}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
VLLM_ENV_DIR="/mmfs1/gscratch/krishna/dan29/conda/envs/vllm"
VLLM_PYTHON="${VLLM_ENV_DIR}/bin/python"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

HUMAN_MODEL_PATH="${HUMAN_MODEL_PATH:?HUMAN_MODEL_PATH must point to local model dir}"
HUMAN_LORA_PATH="${HUMAN_LORA_PATH:-}"
HUMAN_SERVED_NAME="${HUMAN_SERVED_NAME:-qwen35-human}"
SERVER_BACKEND="${SERVER_BACKEND:-auto}"   # auto | hf | vllm
ASSISTANT_CONTROL="${ASSISTANT_CONTROL:-model}"   # model | oracle-verbal
ASSISTANT_PROVIDER="${ASSISTANT_PROVIDER:-openai}"
ASSISTANT_MODEL="${ASSISTANT_MODEL:-gpt-6.2-sol}"
TASK_IDS="${TASK_IDS:-ASK-13003,FIND-14002,GUIDE-14003,NARRATE-12801,ORCHESTRATE-13006,WATCH-14014}"
ARMS="${ARMS:-03_full_duplex}"
PERSONA="${PERSONA:-none}"
HUMAN_POLICY_MODE="${HUMAN_POLICY_MODE:-natural}"
STREAMING_SPEECH="${STREAMING_SPEECH:-0}"
DUPLEX_AWARE="${DUPLEX_AWARE:-1}"
VIDEO_MODE="${VIDEO_MODE:-off}"
SEED="${SEED:-0}"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/local_human_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"
EXTRA_ARGS=("$@")

if [[ "${ASSISTANT_CONTROL}" == "model" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is required when ASSISTANT_CONTROL=model" >&2
  exit 1
fi

IS_DRY_RUN=0
FILTERED_EXTRA=()
for _arg in "${EXTRA_ARGS[@]}"; do
  if [[ "${_arg}" == "--dry-run" ]]; then
    IS_DRY_RUN=1
  else
    FILTERED_EXTRA+=("${_arg}")
  fi
done
EXTRA_ARGS=("${FILTERED_EXTRA[@]}")

echo "=== Local Human Eval Config: ASSISTANT_CONTROL=${ASSISTANT_CONTROL} ASSISTANT_PROVIDER=${ASSISTANT_PROVIDER} ASSISTANT_MODEL=${ASSISTANT_MODEL} HUMAN=${HUMAN_SERVED_NAME} LORA=${HUMAN_LORA_PATH:-none} PERSONA=${PERSONA} TASKS=${TASK_IDS} ==="

export PATH="/mmfs1/gscratch/krishna/dan29/bin:/mmfs1/sw/miniforge3/25.9.1-0/bin:${PATH}"
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export FASTER_WHISPER_CACHE="${FASTER_WHISPER_CACHE:-/mmfs1/gscratch/krishna/dan29/hf/faster-whisper}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-900}"
export LOCAL_VLLM_DUMMY_KEY="local-vllm-no-cost"
if [[ -n "${API_BUDGET_USD:-}" ]]; then
  export INTERACTIVEWORLD_API_BUDGET_USD="${API_BUDGET_USD}"
fi
if [[ -n "${API_BUDGET_LEDGER:-}" ]]; then
  mkdir -p "$(dirname "${API_BUDGET_LEDGER}")"
  export INTERACTIVEWORLD_API_BUDGET_LEDGER="${API_BUDGET_LEDGER}"
fi

LOCAL_CACHE_DIR="/tmp/iw_local_human_cache_${SLURM_JOB_ID:-$$}"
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
mkdir -p "${LOCAL_CACHE_DIR}/xdg" "${LOCAL_CACHE_DIR}/vllm" "${LOCAL_CACHE_DIR}/triton" "${LOCAL_CACHE_DIR}/inductor" "${WARP_CACHE_DIR}" "${ISAAC_SDF_CACHE_DIR}" "${INTERACTIVEWORLD_GENERATED_LABEL_CACHE}" "$(dirname "${INTERACTIVEWORLD_AUTOEXP_CACHE}")" "${OUT_ROOT}"
export XDG_CACHE_HOME="${LOCAL_CACHE_DIR}/xdg"
export VLLM_CACHE_ROOT="${LOCAL_CACHE_DIR}/vllm"
export TRITON_CACHE_DIR="${LOCAL_CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_CACHE_DIR}/inductor"
source "${ASSETS_ENV}"

# Use GPU 1+ for the local Human server if >=2 GPUs allocated; otherwise share single 48GB GPU cleanly (vLLM ~0.68 + Isaac ~4-6GB)
IFS=',' read -r -a ALLOC_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${#ALLOC_GPUS[@]}" -ge 3 ]]; then
  VLLM_GPU="${VLLM_GPU:-$(IFS=,; echo "${ALLOC_GPUS[*]:1}")}"
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.85}"
elif [[ "${#ALLOC_GPUS[@]}" -ge 2 ]]; then
  VLLM_GPU="${VLLM_GPU:-${ALLOC_GPUS[1]}}"
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.85}"
else
  VLLM_GPU="${VLLM_GPU:-${ALLOC_GPUS[0]}}"
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.68}"
fi

VLLM_PORT=$(( 18100 + (${SLURM_JOB_ID:-$$} % 1000) ))
VLLM_LOG="${OUT_ROOT}/vllm_human_${SLURM_JOB_ID:-local}.log"
VLLM_PID=""

cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping local vLLM Human server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Auto-pick server backend: use lightweight HF server on Turing/rtx6k (sm < 80) or when LoRA path is supplied
if [[ "${SERVER_BACKEND}" == "auto" ]]; then
  _cc_major="${GPU_ARCH%%_*}"
  if [[ -n "${HUMAN_LORA_PATH}" ]] || [[ "${_cc_major}" =~ ^[0-9]+$ && "${_cc_major}" -lt 8 ]]; then
    SERVER_BACKEND="hf"
  else
    SERVER_BACKEND="vllm"
  fi
fi

if [[ "${IS_DRY_RUN}" == "1" ]]; then
  VLLM_PORT=18100
else
echo "=== Launching local ${SERVER_BACKEND} Human server on GPU=${VLLM_GPU}, port=${VLLM_PORT} ==="
echo "MODEL=${HUMAN_MODEL_PATH} LORA=${HUMAN_LORA_PATH:-none} SERVED_NAME=${HUMAN_SERVED_NAME}"
if [[ "${SERVER_BACKEND}" == "hf" ]]; then
  LF_PY="/mmfs1/gscratch/krishna/dan29/conda/envs/llamafactory/bin/python"
  _hf_args=(
    --model "${HUMAN_MODEL_PATH}"
    --served-model-name "${HUMAN_SERVED_NAME}"
    --host 127.0.0.1
    --port "${VLLM_PORT}"
    --max-pixels "${HUMAN_MAX_PIXELS:-131072}"
  )
  if [[ -n "${HUMAN_LORA_PATH}" ]]; then
    _hf_args+=(--lora-path "${HUMAN_LORA_PATH}")
  fi
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
    "${LF_PY}" -u "${REPO_ROOT}/scripts/serve_hf_vlm.py" \
    "${_hf_args[@]}" \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
else
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
    LD_LIBRARY_PATH="${VLLM_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${VLLM_PYTHON}" -u -m vllm.entrypoints.openai.api_server \
    --model "${HUMAN_MODEL_PATH}" \
    --served-model-name "${HUMAN_SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization "${VLLM_MEM_UTIL}" \
    --enforce-eager \
    --limit-mm-per-prompt '{"image": 16}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --trust-remote-code \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
fi

# Wait up to 600s for local VLM server readiness (gscratch safetensors contention)
READY=0
for i in $(seq 1 300); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM server exited prematurely. Tail of ${VLLM_LOG}:" >&2
    tail -n 60 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if curl -sSf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    READY=1
    echo "vLLM server ready after $((i*2))s"
    break
  fi
  sleep 2
done
if [[ "${READY}" != "1" ]]; then
  echo "ERROR: vLLM server timed out after 600s. Tail of ${VLLM_LOG}:" >&2
  tail -n 60 "${VLLM_LOG}" >&2 || true
  exit 1
fi
fi

echo "git_commit=${GIT_SHA} assistant_control=${ASSISTANT_CONTROL} assistant_model=${ASSISTANT_MODEL} human_model=${HUMAN_SERVED_NAME} human_path=${HUMAN_MODEL_PATH} persona=${PERSONA} seed=${SEED} tasks=${TASK_IDS} arms=${ARMS} streaming=${STREAMING_SPEECH}" \
  > "${OUT_ROOT}/run_metadata_${SLURM_JOB_ID:-local}.txt"

MATRIX_JSON="${OUT_ROOT}/arm_matrix.json"
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 - \
  "${MATRIX_JSON}" "${OUT_ROOT}" "${TASK_IDS}" "${ARMS}" "${STAMP}" \
  "${ASSISTANT_CONTROL}" "${ASSISTANT_PROVIDER}" "${ASSISTANT_MODEL}" \
  "${HUMAN_SERVED_NAME}" "http://127.0.0.1:${VLLM_PORT}/v1" \
  "${PERSONA}" "${HUMAN_POLICY_MODE}" "${STREAMING_SPEECH}" "${DUPLEX_AWARE}" \
  "${VIDEO_MODE}" "${SEED}" -- "${EXTRA_ARGS[@]}" <<'PY'
import json, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
(
    matrix_json, out_root, task_ids_s, arms_s, stamp,
    a_ctrl, a_prov, a_mod, h_mod, h_url,
    persona, h_pol, streaming, duplex_aware, video_mode, seed
) = fixed

persona_args = ["--human-persona", persona] if persona and persona.lower() not in ("none", "off") else []
policy_args = ["--human-policy-mode", h_pol] if h_pol else []
stream_args = ["--streaming-speech"] if streaming == "1" else []
duplex_args = ["--duplex-aware-assistant"] if (duplex_aware == "1" and a_ctrl == "model") else []

arm_defs = {
    "01_vanilla": [
        "--latency-mode", "off",
        "--tts-mode", "off",
        *persona_args,
        *policy_args,
    ],
    "03_full_duplex": [
        "--latency-mode", "measured",
        "--tts-mode", "kokoro",
        "--audio-tokenizer-mode", "whisper",
        "--human-tts",
        "--barge-in",
        "--action-chunk-s", "1.0",
        *persona_args,
        *policy_args,
        *stream_args,
        *duplex_args,
        "--save-audio-dir", f"{out_root}/03_full_duplex/audio",
    ],
    "03_fd_streaming": [
        "--latency-mode", "measured",
        "--tts-mode", "kokoro",
        "--audio-tokenizer-mode", "whisper",
        "--human-tts",
        "--barge-in",
        "--streaming-speech",
        "--action-chunk-s", "1.0",
        *persona_args,
        *policy_args,
        *duplex_args,
        "--save-audio-dir", f"{out_root}/03_fd_streaming/audio",
    ],
}

arms = []
for name in [a for a in arms_s.split(",") if a]:
    if name not in arm_defs:
        raise SystemExit(f"ERROR: unknown arm {name!r}")
    arms.append({
        "name": name,
        "extra_argv": [
            *arm_defs[name],
            "--tag-prefix", f"IW_local_human_{stamp}_{name}_w0",
        ],
    })

common = [
    "--assistant", a_ctrl,
    "--human-policy", "model",
    "--human-provider", "openai-compatible",
    "--human-base-url", h_url,
    "--human-model", h_mod,
    "--human-api-key-env", "LOCAL_VLLM_DUMMY_KEY",
    "--human-tokens", "1024",
    "--human-frame-cap", "8",
    "--active-gpu", "0",
    "--seed", seed,
    *extra,
]
if a_ctrl == "model":
    common.extend([
        "--assistant-provider", a_prov,
        "--assistant-model", a_mod,
        "--assistant-tokens", "0",
    ])

spec = {
    "output_root": out_root,
    "task_ids": [t for t in task_ids_s.split(",") if t],
    "video_mode": video_mode,
    "common_argv": common,
    "arms": arms,
}
with open(matrix_json, "w", encoding="utf-8") as fh:
    json.dump(spec, fh, indent=2)
    fh.write("\n")
PY

cd "${REPO_ROOT}"
if [[ "${IS_DRY_RUN}" == "1" ]]; then
  cat "${MATRIX_JSON}"
  /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
    --matrix "${MATRIX_JSON}" --dry-run
  exit 0
fi
OVERALL_RC=0
env -u CUDA_VISIBLE_DEVICES /mmfs1/gscratch/krishna/dan29/bin/isaac-python-5.1 \
  "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
  --matrix "${MATRIX_JSON}" --hard-exit || OVERALL_RC=$?

echo ""
echo "=== Local Human Eval Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" \
  "${OUT_ROOT}" --per-family --per-task | tee "${OUT_ROOT}/summary_${SLURM_JOB_ID:-local}.md"
exit "${OVERALL_RC}"
