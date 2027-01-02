#!/usr/bin/env bash
# Hard Gate 2 (Sub-step 2.4): Turnkey Mode-2 Real-Human Anchor launcher.
# Runs an interactive Mode-2 session where the user supervises an embodied assistant
# via the Web UI (default port 8765) across validated short-horizon tasks.
#
# Usage (on a GPU node via salloc/srun, or --dry-run on login node):
#   ASSISTANT_SLOT=qwen35_9b_local FINAL_OUT_ROOT=/mmfs1/gscratch/scrubbed/dan29/iw_v2_runs/human_anchor \
#     bash scripts/run_mode2_human_anchor.sh [--dry-run]
#
# Supported ASSISTANT_SLOT values (5-slot Hard Gate 2 ladder = 1-to-1 with Phase 2.3):
#   - qwen35_4b_local      (local vLLM Qwen3.5-4B FD on GPU 0, $0.00 API cost)
#   - qwen35_9b_local      (local vLLM Qwen3.5-9B FD on GPU 0, $0.00 API cost)
#   - qwen35_9b_tb_local   (local vLLM Qwen3.5-9B TB close-pair on GPU 0, $0.00 API cost)
#   - qwen4_35b_tinker     (upper-ref Qwen/Qwen4-35B-A3B FD via localhost Tinker Vision Bridge)
#   - qwen4_35b_tb_tinker  (upper-ref Qwen/Qwen4-35B-A3B TB close-pair via Tinker Vision Bridge)

set -euo pipefail
export TMPDIR="/tmp"

REPO_ROOT="${REPO_ROOT:-/mmfs1/gscratch/krishna/dan29/interaction-models}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
TINKER_BASE_URL="${TINKER_BASE_URL:-https://serving.thinkingmachines.dev/prod/oai/api/v1}"

# Curated 4-task short-horizon playlist (5 slots x 4 tasks = 20 short Mode-2 eps, ~30 min total; matches Phase 2.3).
DEFAULT_ANCHOR_TASKS="NARRATE-12801:FIND-16000:WATCH-14014:NARRATE-14005"
if [[ -n "${TASK_IDS_COLON:-}" ]]; then
  export TASK_IDS="${TASK_IDS_COLON//:/,}"
elif [[ -z "${TASK_IDS:-}" ]]; then
  export TASK_IDS_COLON="${DEFAULT_ANCHOR_TASKS}"
  export TASK_IDS="${TASK_IDS_COLON//:/,}"
fi
export ASSISTANT_SLOT="${ASSISTANT_SLOT:-qwen35_9b_local}"
export INTERACTIVE_HUMAN_HOST="${INTERACTIVE_HUMAN_HOST:-127.0.0.1}"
export INTERACTIVE_HUMAN_PORT="${INTERACTIVE_HUMAN_PORT:-8765}"
export INTERACTIVE_HUMAN_TIMEOUT_S="${INTERACTIVE_HUMAN_TIMEOUT_S:-300}"
export HUMAN_REACTION_MODE="${HUMAN_REACTION_MODE:-persona}"
export HUMAN_REACTION_S="${HUMAN_REACTION_S:-0.8}"
export HUMAN_REACTION_URGENT_S="${HUMAN_REACTION_URGENT_S:-0.4}"
export HUMAN_REACTION_MAX_S="${HUMAN_REACTION_MAX_S:-1.5}"
export TOKEN_RATE_TTFT_S="${TOKEN_RATE_TTFT_S:-0.20}"
export TOKEN_RATE_TPS="${TOKEN_RATE_TPS:-60.0}"
export SUPERVISOR_VIEW="${SUPERVISOR_VIEW:-tpv}"
export SEED="${SEED:-0}"
export VIDEO_MODE="${VIDEO_MODE:-off}"
export FINAL_OUT_ROOT="${FINAL_OUT_ROOT:?FINAL_OUT_ROOT required}"
export LOCAL_VLLM_4B_MODEL_PATH="${LOCAL_VLLM_4B_MODEL_PATH:-/mmfs1/gscratch/krishna/dan29/hf/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"
export LOCAL_VLLM_MODEL_PATH="${LOCAL_VLLM_MODEL_PATH:-/mmfs1/gscratch/krishna/dan29/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
export VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.55}"
export VLLM_ENV_DIR="${VLLM_ENV_DIR:-/mmfs1/gscratch/krishna/dan29/conda/envs/vllm}"
export VLLM_PYTHON="${VLLM_PYTHON:-${VLLM_ENV_DIR}/bin/python}"

DRY_RUN=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    PASS_ARGS+=("${arg}")
  fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
  VLLM_PORT=18765
  BRIDGE_PORT=18905
else
  VLLM_PORT=$(( 18700 + (${SLURM_JOB_ID:-$$} % 500) ))
  BRIDGE_PORT=$(( 19200 + (${SLURM_JOB_ID:-$$} % 500) ))
fi

case "${ASSISTANT_SLOT}" in
  qwen35_4b_local)
    USE_LOCAL_VLLM=1
    USE_TINKER_BRIDGE=0
    A_DUPLEX="full_duplex"
    VLLM_MODEL_DIR="${LOCAL_VLLM_4B_MODEL_PATH}"
    VLLM_SERVED_NAME="qwen35-4b"
    A_PROV="openai-compatible"
    A_MODEL="qwen35-4b"
    A_URL="http://127.0.0.1:${VLLM_PORT}/v1"
    A_KEY_ENV="LOCAL_VLLM_DUMMY_KEY"
    A_LAT_MODE="${LATENCY_MODE:-token_rate}"
    A_TOKENS="1024"
    A_FCAP="12"
    export LOCAL_VLLM_DUMMY_KEY="local-vllm-no-cost"
    ;;
  qwen35_9b_local)
    USE_LOCAL_VLLM=1
    USE_TINKER_BRIDGE=0
    A_DUPLEX="full_duplex"
    VLLM_MODEL_DIR="${LOCAL_VLLM_MODEL_PATH}"
    VLLM_SERVED_NAME="qwen35-9b"
    A_PROV="openai-compatible"
    A_MODEL="qwen35-9b"
    A_URL="http://127.0.0.1:${VLLM_PORT}/v1"
    A_KEY_ENV="LOCAL_VLLM_DUMMY_KEY"
    A_LAT_MODE="${LATENCY_MODE:-token_rate}"
    A_TOKENS="1024"
    A_FCAP="12"
    export LOCAL_VLLM_DUMMY_KEY="local-vllm-no-cost"
    ;;
  qwen35_9b_tb_local)
    USE_LOCAL_VLLM=1
    USE_TINKER_BRIDGE=0
    A_DUPLEX="turn_based"
    VLLM_MODEL_DIR="${LOCAL_VLLM_MODEL_PATH}"
    VLLM_SERVED_NAME="qwen35-9b"
    A_PROV="openai-compatible"
    A_MODEL="qwen35-9b"
    A_URL="http://127.0.0.1:${VLLM_PORT}/v1"
    A_KEY_ENV="LOCAL_VLLM_DUMMY_KEY"
    A_LAT_MODE="${LATENCY_MODE:-token_rate}"
    A_TOKENS="1024"
    A_FCAP="12"
    export LOCAL_VLLM_DUMMY_KEY="local-vllm-no-cost"
    ;;
  qwen4_35b_tinker)
    USE_LOCAL_VLLM=0
    USE_TINKER_BRIDGE=1
    A_DUPLEX="full_duplex"
    VLLM_MODEL_DIR=""
    VLLM_SERVED_NAME=""
    A_PROV="openai-compatible"
    A_MODEL="Qwen/Qwen4-35B-A3B"
    A_URL="http://127.0.0.1:${BRIDGE_PORT}/v1"
    A_KEY_ENV="TINKER_BRIDGE_LOCAL_KEY"
    A_LAT_MODE="${LATENCY_MODE:-token_rate}"
    A_TOKENS="1024"
    A_FCAP="12"
    export TINKER_BRIDGE_LOCAL_KEY="tinker-vision-bridge"
    ;;
  qwen4_35b_tb_tinker)
    USE_LOCAL_VLLM=0
    USE_TINKER_BRIDGE=1
    A_DUPLEX="turn_based"
    VLLM_MODEL_DIR=""
    VLLM_SERVED_NAME=""
    A_PROV="openai-compatible"
    A_MODEL="Qwen/Qwen4-35B-A3B"
    A_URL="http://127.0.0.1:${BRIDGE_PORT}/v1"
    A_KEY_ENV="TINKER_BRIDGE_LOCAL_KEY"
    A_LAT_MODE="${LATENCY_MODE:-token_rate}"
    A_TOKENS="1024"
    A_FCAP="12"
    export TINKER_BRIDGE_LOCAL_KEY="tinker-vision-bridge"
    ;;
  *)
    echo "ERROR: unknown ASSISTANT_SLOT=${ASSISTANT_SLOT} (expected qwen35_4b_local | qwen35_9b_local | qwen35_9b_tb_local | qwen4_35b_tinker | qwen4_35b_tb_tinker)" >&2
    exit 2
    ;;
esac

STAMP="$(date +%Y%m%d_%H%M%S)"
SLOT_OUT="${FINAL_OUT_ROOT}/${ASSISTANT_SLOT}"
MATRIX_JSON="/tmp/iw_human_anchor_${ASSISTANT_SLOT}_$$.json"
trap 'rm -f "${MATRIX_JSON}" || true' EXIT

/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 - \
  "${MATRIX_JSON}" "${SLOT_OUT}" "${TASK_IDS}" "${STAMP}" "${ASSISTANT_SLOT}" \
  "${A_PROV}" "${A_MODEL}" "${A_URL}" "${A_KEY_ENV}" "${A_LAT_MODE}" "${TOKEN_RATE_TTFT_S}" "${TOKEN_RATE_TPS}" "${A_DUPLEX}" "${A_TOKENS}" "${A_FCAP}" \
  "${INTERACTIVE_HUMAN_HOST}" "${INTERACTIVE_HUMAN_PORT}" "${INTERACTIVE_HUMAN_TIMEOUT_S}" \
  "${HUMAN_REACTION_MODE}" "${HUMAN_REACTION_S}" "${HUMAN_REACTION_URGENT_S}" "${HUMAN_REACTION_MAX_S}" "${SUPERVISOR_VIEW}" "${SEED}" "${VIDEO_MODE}" -- "${PASS_ARGS[@]}" <<'PY'
import json, math, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
(
    matrix_json, out_root, task_ids_s, stamp, slot,
    a_prov, a_mod, a_url, a_key_env, a_lat_mode, tr_ttft_s, tr_tps, a_duplex, a_toks, a_fcap,
    ih_host, ih_port, ih_timeout, h_rmode, h_rs, h_rurg, h_rmax, sup_view, seed, video_mode,
) = fixed

if a_lat_mode not in ("off", "fixed", "measured", "token_rate"):
    sys.stderr.write(f"ERROR: LATENCY_MODE invalid ({a_lat_mode!r})\n")
    sys.exit(2)
if h_rmode not in ("off", "fixed", "measured", "persona"):
    sys.stderr.write(f"ERROR: HUMAN_REACTION_MODE invalid ({h_rmode!r})\n")
    sys.exit(2)
lat_args = ["--latency-mode", a_lat_mode]
for name, flag, raw_v, strictly_pos in (
    ("TOKEN_RATE_TTFT_S", "--token-rate-ttft-s", tr_ttft_s, False),
    ("TOKEN_RATE_TPS", "--token-rate-tps", tr_tps, True),
):
    if raw_v != "":
        fv = float(raw_v)
        if not math.isfinite(fv) or (fv <= 0.0 if strictly_pos else fv < 0.0):
            sys.stderr.write(f"ERROR: {name} out of range ({raw_v!r})\n")
            sys.exit(2)
        lat_args.extend([flag, str(fv)])
h_react_args = ["--human-reaction-mode", h_rmode]
for name, flag, raw_v in (
    ("HUMAN_REACTION_S", "--human-reaction-s", h_rs),
    ("HUMAN_REACTION_URGENT_S", "--human-reaction-urgent-s", h_rurg),
    ("HUMAN_REACTION_MAX_S", "--human-reaction-max-s", h_rmax),
):
    if raw_v != "":
        fv = float(raw_v)
        if not math.isfinite(fv) or fv < 0.0:
            sys.stderr.write(f"ERROR: {name} out of range ({raw_v!r})\n")
            sys.exit(2)
        h_react_args.extend([flag, str(fv)])

duplex_args = (
    [
        "--barge-in",
        "--action-chunk-s", "1.0",
        "--manip-chunk-s", "0.5",
        "--streaming-speech",
        "--simultaneous-talk-over",
        "--assistant-stream-ttft",
    ]
    if a_duplex == "full_duplex"
    else [
        "--action-chunk-s", "0.0",
        "--manip-chunk-s", "0.0",
    ]
)

spec = {
    "output_root": out_root,
    "task_ids": [t for t in task_ids_s.split(",") if t],
    "video_mode": video_mode,
    "common_argv": [
        "--assistant", "model",
        "--assistant-provider", a_prov,
        "--assistant-model", a_mod,
        "--assistant-base-url", a_url,
        "--assistant-api-key-env", a_key_env,
        "--assistant-tokens", a_toks,
        "--assistant-frame-cap", a_fcap,
        "--human-policy", "model",
        "--human-provider", "interactive",
        "--human-model", "real-human",
        "--interactive-human-host", ih_host,
        "--interactive-human-port", ih_port,
        "--interactive-human-mode", "web",
        "--interactive-human-timeout-s", ih_timeout,
        "--active-gpu", "0",
        "--seed", seed,
        "--io-capture", "auto",
    ],
    "arms": [
        {
            "name": f"human_anchor_{slot}",
            "extra_argv": [
                "--role-mode", "embodied_assistant",
                "--supervisor-view", sup_view,
                "--assistant-object-interface", "nl_id_free",
                *lat_args,
                *h_react_args,
                "--tts-mode", "kokoro",
                "--audio-tokenizer-mode", "whisper",
                "--whisper-model", "small.en",
                "--tts-pronunciation-mode", "spell_acronyms",
                "--asr-normalize-acronyms",
                "--human-tts",
                *duplex_args,
                "--assistant-latest-frame-max-side", "1024",
                "--max-sim-time-s", "0.0",
                "--tag-prefix", f"IW_m2_anchor_{stamp}_{slot}",
                *extra,
            ],
        }
    ],
}
with open(matrix_json, "w", encoding="utf-8") as fh:
    json.dump(spec, fh, indent=2)
    fh.write("\n")
PY

if [[ "${DRY_RUN}" == "1" ]]; then
  cat "${MATRIX_JSON}"
  /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
    --matrix "${MATRIX_JSON}" --dry-run
  exit 0
fi

mkdir -p "${SLOT_OUT}"
echo "=== Real-Human Anchor (${ASSISTANT_SLOT}) ==="
echo "If running on a Hyak compute node ($(hostname)), forward the Web UI from your laptop:"
echo "  ssh -L ${INTERACTIVE_HUMAN_PORT}:127.0.0.1:${INTERACTIVE_HUMAN_PORT} -J dan29@klone.hyak.uw.edu dan29@$(hostname)"
echo "Then open http://127.0.0.1:${INTERACTIVE_HUMAN_PORT}/ in Chrome/Edge."
echo "Shortcuts: Enter=interrupt/silent | Alt+E=error | Alt+S=silent | Alt+D=done"

VLLM_PID=""
BRIDGE_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  if [[ -n "${BRIDGE_PID}" ]] && kill -0 "${BRIDGE_PID}" 2>/dev/null; then
    kill "${BRIDGE_PID}" 2>/dev/null || true
    wait "${BRIDGE_PID}" 2>/dev/null || true
  fi
  rm -f "${MATRIX_JSON}" || true
}
trap cleanup EXIT TERM INT

export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export FASTER_WHISPER_CACHE="/mmfs1/gscratch/krishna/dan29/hf/faster-whisper"
export INTERACTIVEWORLD_AUDIO_DEVICE="${INTERACTIVEWORLD_AUDIO_DEVICE:-auto}"
export INTERACTIVEWORLD_API_BUDGET_USD="${LOCAL_JOB_BUDGET_USD:-25}"
export INTERACTIVEWORLD_API_BUDGET_LEDGER="${SLOT_OUT}/job_budget_${STAMP}.json"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export APPTAINERENV_no_proxy="${no_proxy}"

if [[ "${USE_LOCAL_VLLM}" == "1" ]]; then
  export TRANSFORMERS_OFFLINE=1
  export VLLM_USE_FLASHINFER_SAMPLER=0
  VLLM_LOG="${SLOT_OUT}/vllm_anchor_${STAMP}.log"
  IFS=',' read -r -a ALLOC_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
  VLLM_GPU="${VLLM_GPU:-${ALLOC_GPUS[0]}}"
  env -u VLLM_ENV_DIR -u VLLM_MEM_UTIL -u VLLM_PYTHON \
    CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
    LD_LIBRARY_PATH="${VLLM_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${VLLM_PYTHON}" -u -m vllm.entrypoints.openai.api_server \
    --model "${VLLM_MODEL_DIR}" \
    --served-model-name "${VLLM_SERVED_NAME}" \
    --host 127.0.0.1 --port "${VLLM_PORT}" \
    --dtype bfloat16 --max-model-len 16384 \
    --gpu-memory-utilization "${VLLM_MEM_UTIL}" \
    --enforce-eager --limit-mm-per-prompt '{"image": 32}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --trust-remote-code > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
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

if [[ "${USE_TINKER_BRIDGE}" == "1" ]]; then
  if [[ -z "${TINKER_API_KEY:-}" ]]; then
    echo "ERROR: TINKER_API_KEY must be set for ${ASSISTANT_SLOT}" >&2
    exit 2
  fi
  BRIDGE_LOG="${SLOT_OUT}/tinker_bridge_${STAMP}.log"
  "${VLLM_PYTHON}" -u "${REPO_ROOT}/scripts/tinker_oai_vision_bridge.py" \
    --host 127.0.0.1 --port "${BRIDGE_PORT}" --role assistant > "${BRIDGE_LOG}" 2>&1 &
  BRIDGE_PID=$!
  READY=0
  for i in $(seq 1 60); do
    if ! kill -0 "${BRIDGE_PID}" 2>/dev/null; then
      echo "ERROR: Tinker vision bridge exited prematurely. Tail of ${BRIDGE_LOG}:" >&2
      tail -n 40 "${BRIDGE_LOG}" >&2 || true
      exit 1
    fi
    if curl -sSf "http://127.0.0.1:${BRIDGE_PORT}/v1/models" >/dev/null 2>&1; then
      READY=1
      echo "Tinker vision bridge ready after ${i}s"
      break
    fi
    sleep 1
  done
  if [[ "${READY}" != "1" ]]; then
    echo "ERROR: Tinker vision bridge timed out." >&2
    exit 1
  fi
fi

source "${ASSETS_ENV}"
cd "${REPO_ROOT}"
env -u CUDA_VISIBLE_DEVICES /mmfs1/gscratch/krishna/dan29/bin/isaac-python-5.1 \
  "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
  --matrix "${MATRIX_JSON}" --hard-exit
