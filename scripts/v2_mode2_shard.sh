#!/usr/bin/env bash
#SBATCH --job-name=iw_v2_m2
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|l40|a40
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/mmfs1/gscratch/scrubbed/dan29/iw_v2_logs/iw_v2_m2_%x_%j.log

# Mode-2 (Embodied Interruptible Assistant) shard launcher via run_arm_matrix.py.
# Stages on node-local /tmp, muxes synced 12fps CFR A/V MP4s, and syncs to FINAL_OUT_ROOT.

set -euo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1 || true; set -u
export TMPDIR="/tmp"

REPO_ROOT="${REPO_ROOT:-/mmfs1/gscratch/krishna/dan29/interaction-models}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

export LOCAL_VLLM_MODEL_PATH="${LOCAL_VLLM_MODEL_PATH:-}"
export LOCAL_VLLM_SERVED_NAME="${LOCAL_VLLM_SERVED_NAME:-qwen35-9b}"
export VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.60}"
export VLLM_STARTUP_TIMEOUT_S="${VLLM_STARTUP_TIMEOUT_S:-1200}"
export VLLM_ENV_DIR="${VLLM_ENV_DIR:-/mmfs1/gscratch/krishna/dan29/conda/envs/vllm}"
export VLLM_PYTHON="${VLLM_PYTHON:-${VLLM_ENV_DIR}/bin/python}"
if [[ -n "${LOCAL_VLLM_MODEL_PATH}" ]]; then
  export ASSISTANT_PROVIDER="${ASSISTANT_PROVIDER:-openai-compatible}"
  export ASSISTANT_MODEL="${ASSISTANT_MODEL:-${LOCAL_VLLM_SERVED_NAME}}"
  export HUMAN_PROVIDER="${HUMAN_PROVIDER:-openai-compatible}"
  export HUMAN_MODEL="${HUMAN_MODEL:-${LOCAL_VLLM_SERVED_NAME}}"
  export ASSISTANT_TOKENS="${ASSISTANT_TOKENS:-1024}"
  export ASSISTANT_FRAME_CAP="${ASSISTANT_FRAME_CAP:-12}"
  export LOCAL_VLLM_DUMMY_KEY="local-vllm-no-cost"
  export TRANSFORMERS_OFFLINE=1
  export VLLM_USE_FLASHINFER_SAMPLER=0
  export INTERACTIVEWORLD_AUDIO_DEVICE="${INTERACTIVEWORLD_AUDIO_DEVICE:-cpu}"
else
  export ASSISTANT_PROVIDER="${ASSISTANT_PROVIDER:-openai}"
  export ASSISTANT_MODEL="${ASSISTANT_MODEL:?ASSISTANT_MODEL required}"
  export HUMAN_PROVIDER="${HUMAN_PROVIDER:-openai}"
  export HUMAN_MODEL="${HUMAN_MODEL:?HUMAN_MODEL required}"
  export ASSISTANT_TOKENS="${ASSISTANT_TOKENS:-0}"
  export ASSISTANT_FRAME_CAP="${ASSISTANT_FRAME_CAP:-32}"
fi
export ASSISTANT_BASE_URL="${ASSISTANT_BASE_URL:-}"
export ASSISTANT_API_KEY_ENV="${ASSISTANT_API_KEY_ENV:-}"
export HUMAN_BASE_URL="${HUMAN_BASE_URL:-}"
export HUMAN_API_KEY_ENV="${HUMAN_API_KEY_ENV:-}"
export HUMAN_REACTION_MODE="${HUMAN_REACTION_MODE:-}"
export HUMAN_REACTION_S="${HUMAN_REACTION_S:-}"
export HUMAN_REACTION_URGENT_S="${HUMAN_REACTION_URGENT_S:-}"
export HUMAN_REACTION_MAX_S="${HUMAN_REACTION_MAX_S:-}"
export USE_TINKER_BRIDGE="${USE_TINKER_BRIDGE:-0}"
export LATENCY_MODE="${LATENCY_MODE:-measured}"
export TOKEN_RATE_TTFT_S="${TOKEN_RATE_TTFT_S:-}"
export TOKEN_RATE_TPS="${TOKEN_RATE_TPS:-}"
export SUPERVISOR_VIEW="${SUPERVISOR_VIEW:-tpv}"
export ASSISTANT_OBJECT_INTERFACE="${ASSISTANT_OBJECT_INTERFACE:-nl_id_free}"
export ASSISTANT_POLL_INTERVAL_S="${ASSISTANT_POLL_INTERVAL_S:-}"
export PERSONA="${PERSONA:-safety_stepper}"
export HUMAN_POLICY_MODE="${HUMAN_POLICY_MODE:-persona_audit}"
if [[ -n "${TASK_IDS_COLON:-}" ]]; then
  export TASK_IDS="${TASK_IDS_COLON//:/,}"
fi
export TASK_IDS="${TASK_IDS:?TASK_IDS or TASK_IDS_COLON required}"
export SEED="${SEED:-0}"
export VIDEO_MODE="${VIDEO_MODE:-all}"
export DUPLEX_MODE="${DUPLEX_MODE:-full_duplex}"
export IO_CAPTURE="${IO_CAPTURE:-}"
export KEEP_ASSISTANT_IO_IMAGES="${KEEP_ASSISTANT_IO_IMAGES:-0}"
export N_ROLLOUTS="${N_ROLLOUTS:-1}"
export LOCAL_JOB_BUDGET_USD="${LOCAL_JOB_BUDGET_USD:-8}"
export FINAL_OUT_ROOT="${FINAL_OUT_ROOT:?FINAL_OUT_ROOT required}"
export FASTER_WHISPER_CACHE="${FASTER_WHISPER_CACHE:-/mmfs1/gscratch/krishna/dan29/hf/faster-whisper}"
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export APPTAINERENV_PREPEND_PATH=/mmfs1/gscratch/krishna/dan29/bin
export PATH="/mmfs1/gscratch/krishna/dan29/bin:/mmfs1/sw/miniforge3/25.9.1-0/bin:${PATH}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export PYTHONUNBUFFERED=1

DRY_RUN=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    PASS_ARGS+=("${arg}")
  fi
done

JID="${SLURM_JOB_ID:-local_$$}"
LOCAL_BASE="/tmp/iw_m2_${JID}"
LOCAL_OUT="${LOCAL_BASE}/out"
LOCAL_CACHE="${LOCAL_BASE}/cache"
LOCAL_BUDGET="${LOCAL_BASE}/job_budget_${JID}.json"
MATRIX_JSON="${LOCAL_BASE}/arm_matrix.json"
if [[ "${DRY_RUN}" == "1" ]]; then
  VLLM_PORT=18200
  BRIDGE_PORT=19200
else
  VLLM_PORT=$(( 18200 + (${SLURM_JOB_ID:-$$} % 1000) ))
  BRIDGE_PORT=$(( 19200 + (${SLURM_JOB_ID:-$$} % 1000) ))
fi
VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
BRIDGE_URL="http://127.0.0.1:${BRIDGE_PORT}/v1"
if [[ "${ASSISTANT_BASE_URL}" == "tinker-bridge" ]]; then
  USE_TINKER_BRIDGE=1
  export ASSISTANT_PROVIDER="openai-compatible"
  export ASSISTANT_BASE_URL="${BRIDGE_URL}"
  export ASSISTANT_API_KEY_ENV="${ASSISTANT_API_KEY_ENV:-TINKER_BRIDGE_LOCAL_KEY}"
  export TINKER_BRIDGE_LOCAL_KEY="tinker-vision-bridge"
fi
if [[ "${HUMAN_BASE_URL}" == "tinker-bridge" ]]; then
  USE_TINKER_BRIDGE=1
  export HUMAN_PROVIDER="openai-compatible"
  export HUMAN_BASE_URL="${BRIDGE_URL}"
  export HUMAN_API_KEY_ENV="${HUMAN_API_KEY_ENV:-TINKER_BRIDGE_LOCAL_KEY}"
  export TINKER_BRIDGE_LOCAL_KEY="tinker-vision-bridge"
fi
if [[ "${DRY_RUN}" != "1" && ( "${ASSISTANT_PROVIDER}" == "openai" || "${HUMAN_PROVIDER}" == "openai" ) && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is unset after sourcing ~/.bashrc" >&2
  exit 1
fi
if [[ "${DRY_RUN}" != "1" && "${USE_TINKER_BRIDGE}" == "1" && -z "${TINKER_API_KEY:-}" ]]; then
  echo "ERROR: TINKER_API_KEY is unset for tinker-bridge" >&2
  exit 1
fi

mkdir -p "${LOCAL_OUT}"

on_exit() {
  local rc=$?
  stop_vllm >/dev/null 2>&1 || true
  rm -rf "${LOCAL_BASE}" || true
  exit "${rc}"
}
trap 'on_exit' EXIT

/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 - \
  "${MATRIX_JSON}" "${LOCAL_OUT}" "${TASK_IDS}" "${STAMP}" \
  "${ASSISTANT_PROVIDER}" "${ASSISTANT_MODEL}" "${ASSISTANT_TOKENS}" "${ASSISTANT_FRAME_CAP}" \
  "${HUMAN_PROVIDER}" "${HUMAN_MODEL}" \
  "${SUPERVISOR_VIEW}" "${ASSISTANT_OBJECT_INTERFACE}" "${ASSISTANT_POLL_INTERVAL_S}" "${PERSONA}" "${HUMAN_POLICY_MODE}" \
  "${VIDEO_MODE}" "${DUPLEX_MODE}" "${IO_CAPTURE}" "${N_ROLLOUTS}" "${SEED}" "${LOCAL_VLLM_MODEL_PATH}" "${VLLM_URL}" \
  "${ASSISTANT_BASE_URL}" "${ASSISTANT_API_KEY_ENV}" "${HUMAN_BASE_URL}" "${HUMAN_API_KEY_ENV}" \
  "${HUMAN_REACTION_MODE}" "${HUMAN_REACTION_S}" "${HUMAN_REACTION_URGENT_S}" "${HUMAN_REACTION_MAX_S}" \
  "${LATENCY_MODE}" "${TOKEN_RATE_TTFT_S}" "${TOKEN_RATE_TPS}" -- "${PASS_ARGS[@]}" <<'PY'
import json, math, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
(
    matrix_json, out_root, task_ids_s, stamp,
    a_prov, a_mod, a_toks, a_fcap, h_prov, h_mod,
    sup_view, a_obj_iface, a_poll_s, persona, h_pol, video_mode, duplex_mode, io_capture, n_rollouts_s, seed,
    local_vllm_model, vllm_url,
    a_base_url, a_key_env, h_base_url, h_key_env,
    h_react_mode, h_react_s, h_react_urg_s, h_react_max_s,
    lat_mode, tr_ttft_s, tr_tps,
) = fixed

if duplex_mode not in ("full_duplex", "turn_based"):
    sys.stderr.write(f"ERROR: DUPLEX_MODE must be 'full_duplex' or 'turn_based' (got {duplex_mode!r})\n")
    sys.exit(2)
duplex_args = (
    [
        "--barge-in",
        "--action-chunk-s", "1.0",
        "--manip-chunk-s", "0.5",
        "--streaming-speech",
        "--simultaneous-talk-over",
        "--assistant-stream-ttft",
    ]
    if duplex_mode == "full_duplex"
    else [
        "--action-chunk-s", "0.0",
        "--manip-chunk-s", "0.0",
    ]
)

try:
    n_rollouts = int(n_rollouts_s or "1")
except ValueError:
    sys.stderr.write(f"ERROR: N_ROLLOUTS must be an integer >= 1 (got {n_rollouts_s!r})\n")
    sys.exit(2)
if n_rollouts < 1:
    sys.stderr.write(f"ERROR: N_ROLLOUTS must be >= 1 (got {n_rollouts!r})\n")
    sys.exit(2)

if io_capture not in ("", "auto", "off"):
    sys.stderr.write(
        f"ERROR: IO_CAPTURE must be one of '', 'auto', 'off' (got {io_capture!r})\n"
    )
    sys.exit(2)
io_cap_args = []
if io_capture:
    io_cap_args = ["--io-capture", io_capture]
elif video_mode == "off":
    io_cap_args = ["--io-capture", "off"]

persona_args = ["--human-persona", persona] if persona and persona.lower() not in ("none", "off") else []
policy_args = ["--human-policy-mode", h_pol] if h_pol else []
poll_args = []
if a_poll_s != "":
    try:
        val = float(a_poll_s)
    except ValueError:
        sys.stderr.write(f"ERROR: ASSISTANT_POLL_INTERVAL_S must be a finite number >= 0 (got {a_poll_s!r})\n")
        sys.exit(2)
    if not math.isfinite(val) or val < 0.0:
        sys.stderr.write(f"ERROR: ASSISTANT_POLL_INTERVAL_S must be finite and >= 0 (got {a_poll_s!r})\n")
        sys.exit(2)
    if val > 0.0:
        poll_args = ["--assistant-poll-interval-s", str(val)]

a_url_args = []
if a_base_url:
    a_url_args.extend(["--assistant-base-url", a_base_url])
    if a_key_env:
        a_url_args.extend(["--assistant-api-key-env", a_key_env])
elif a_prov == "openai-compatible" and local_vllm_model:
    a_url_args = ["--assistant-base-url", vllm_url, "--assistant-api-key-env", "LOCAL_VLLM_DUMMY_KEY"]
h_url_args = []
if h_base_url:
    h_url_args.extend(["--human-base-url", h_base_url])
    if h_key_env:
        h_url_args.extend(["--human-api-key-env", h_key_env])
elif h_prov == "openai-compatible" and local_vllm_model:
    h_url_args = ["--human-base-url", vllm_url, "--human-api-key-env", "LOCAL_VLLM_DUMMY_KEY"]

h_react_args = []
if h_react_mode:
    if h_react_mode not in ("off", "fixed", "measured", "persona"):
        sys.stderr.write(f"ERROR: HUMAN_REACTION_MODE must be off/fixed/measured/persona (got {h_react_mode!r})\n")
        sys.exit(2)
    h_react_args.extend(["--human-reaction-mode", h_react_mode])
for env_name, flag, raw_v in (
    ("HUMAN_REACTION_S", "--human-reaction-s", h_react_s),
    ("HUMAN_REACTION_URGENT_S", "--human-reaction-urgent-s", h_react_urg_s),
    ("HUMAN_REACTION_MAX_S", "--human-reaction-max-s", h_react_max_s),
):
    if raw_v != "":
        try:
            fv = float(raw_v)
        except ValueError:
            sys.stderr.write(f"ERROR: {env_name} must be finite >= 0 (got {raw_v!r})\n")
            sys.exit(2)
        if not math.isfinite(fv) or fv < 0.0:
            sys.stderr.write(f"ERROR: {env_name} must be finite >= 0 (got {raw_v!r})\n")
            sys.exit(2)
        h_react_args.extend([flag, str(fv)])

common = [
    "--assistant", "model",
    "--assistant-provider", a_prov,
    "--assistant-model", a_mod,
    *a_url_args,
    "--assistant-tokens", str(a_toks),
    "--assistant-frame-cap", str(a_fcap),
    "--human-policy", "model",
    "--human-provider", h_prov,
    "--human-model", h_mod,
    *h_url_args,
    "--human-tokens", "2048",
    "--human-frame-cap", "8",
    "--active-gpu", "0",
    "--seed", seed,
    *io_cap_args,
    *extra,
]

if lat_mode not in ("off", "fixed", "measured", "token_rate"):
    sys.stderr.write(f"ERROR: LATENCY_MODE must be off/fixed/measured/token_rate (got {lat_mode!r})\n")
    sys.exit(2)
lat_args = ["--latency-mode", lat_mode]
for env_name, flag, raw_v, strictly_pos in (
    ("TOKEN_RATE_TTFT_S", "--token-rate-ttft-s", tr_ttft_s, False),
    ("TOKEN_RATE_TPS", "--token-rate-tps", tr_tps, True),
):
    if raw_v != "":
        try:
            fv = float(raw_v)
        except ValueError:
            sys.stderr.write(f"ERROR: {env_name} must be finite (got {raw_v!r})\n")
            sys.exit(2)
        if not math.isfinite(fv) or (fv <= 0.0 if strictly_pos else fv < 0.0):
            sys.stderr.write(f"ERROR: {env_name} out of range (got {raw_v!r})\n")
            sys.exit(2)
        lat_args.extend([flag, str(fv)])

base_arm_extra = [
    "--role-mode", "embodied_assistant",
    "--supervisor-view", sup_view,
    "--assistant-object-interface", a_obj_iface,
    *poll_args,
    *lat_args,
    "--tts-mode", "kokoro",
    "--audio-tokenizer-mode", "whisper",
    "--whisper-model", "small.en",
    "--tts-pronunciation-mode", "spell_acronyms",
    "--asr-normalize-acronyms",
    "--human-tts",
    *duplex_args,
    "--assistant-latest-frame-max-side", "1024",
    "--max-sim-time-s", "0.0",
    *persona_args,
    *policy_args,
    *h_react_args,
]

arms = []
if n_rollouts == 1:
    save_audio_args = [] if video_mode == "off" else ["--save-audio-dir", f"{out_root}/01_mode2_embodied/audio"]
    arms.append({
        "name": "01_mode2_embodied",
        "extra_argv": [
            *base_arm_extra,
            *save_audio_args,
            "--tag-prefix", f"IW_m2_{stamp}_01_mode2_embodied_w0",
        ],
    })
else:
    for k in range(n_rollouts):
        arm_name = f"{k + 1:02d}_mode2_r{k}"
        save_audio_args = [] if video_mode == "off" else ["--save-audio-dir", f"{out_root}/{arm_name}/audio"]
        arms.append({
            "name": arm_name,
            "extra_argv": [
                *base_arm_extra,
                *save_audio_args,
                "--tag-prefix", f"IW_m2_{stamp}_{arm_name}_w0",
            ],
        })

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

if [[ "${DRY_RUN}" == "1" ]]; then
  cat "${MATRIX_JSON}"
  /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
    --matrix "${MATRIX_JSON}" --dry-run
  rm -rf "${LOCAL_BASE}" || true
  exit 0
fi

mkdir -p "${LOCAL_CACHE}/warp" "${LOCAL_CACHE}/labels" "${LOCAL_CACHE}/sdf_v1" "${LOCAL_CACHE}/xdg"
if [[ -f /mmfs1/gscratch/krishna/dan29/cache/autoexp_cache.json ]]; then
  cp /mmfs1/gscratch/krishna/dan29/cache/autoexp_cache.json "${LOCAL_CACHE}/autoexp_cache.json" || true
fi
if [[ -d /mmfs1/gscratch/krishna/dan29/cache/labels ]]; then
  cp -r /mmfs1/gscratch/krishna/dan29/cache/labels/. "${LOCAL_CACHE}/labels/" || true
fi
if [[ -d /mmfs1/gscratch/krishna/dan29/cache/sdf_v1 ]]; then
  for f in /mmfs1/gscratch/krishna/dan29/cache/sdf_v1/*.npz; do
    [[ -f "$f" ]] && ln -sf "$f" "${LOCAL_CACHE}/sdf_v1/$(basename "$f")"
  done
fi

export TMPDIR="/tmp"
export XDG_CACHE_HOME="${LOCAL_CACHE}/xdg"
export WARP_CACHE_DIR="${LOCAL_CACHE}/warp"
export INTERACTIVEWORLD_AUTOEXP_CACHE="${LOCAL_CACHE}/autoexp_cache.json"
export INTERACTIVEWORLD_GENERATED_LABEL_CACHE="${LOCAL_CACHE}/labels"
export ISAAC_SDF_CACHE_DIR="${LOCAL_CACHE}/sdf_v1"
export INTERACTIVEWORLD_API_BUDGET_USD="${LOCAL_JOB_BUDGET_USD}"
export INTERACTIVEWORLD_API_BUDGET_LEDGER="${LOCAL_BUDGET}"
export INTERACTIVEWORLD_AUDIO_DEVICE="${INTERACTIVEWORLD_AUDIO_DEVICE:-auto}"

SYNCED=0
CHILD_PID=""
VLLM_PID=""
BRIDGE_PID=""
VLLM_LOG="${LOCAL_OUT}/vllm_server_${JID}.log"
BRIDGE_LOG="${LOCAL_OUT}/tinker_bridge_${JID}.log"

stop_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping local vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  VLLM_PID=""
  if [[ -n "${BRIDGE_PID}" ]] && kill -0 "${BRIDGE_PID}" 2>/dev/null; then
    echo "Stopping Tinker Vision Bridge (pid=${BRIDGE_PID})..."
    kill "${BRIDGE_PID}" 2>/dev/null || true
    wait "${BRIDGE_PID}" 2>/dev/null || true
  fi
  BRIDGE_PID=""
}

mux_av() {
  if [[ "${VIDEO_MODE}" == "off" ]]; then
    return 0
  fi
  for vid_dir in "${LOCAL_OUT}"/*/videos; do
    if [[ -d "${vid_dir}" ]]; then
      local arm_dir
      arm_dir="$(dirname "${vid_dir}")"
      echo "=== Muxing synced audio+video in ${arm_dir} ==="
      /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/mux_episode_av.py" \
        --arm-dir "${arm_dir}" || echo "WARNING: mux_episode_av.py exited non-zero" >&2
    fi
  done
}

sync_back() {
  if [[ "${SYNCED}" == "1" ]]; then
    return 0
  fi
  SYNCED=1
  mux_av || true
  local rsync_excludes=(--exclude='audio/')
  if [[ "${KEEP_ASSISTANT_IO_IMAGES}" != "1" ]]; then
    rsync_excludes+=(--exclude='*_io/turn*_img*.png')
  fi
  echo "=== Syncing ${LOCAL_OUT} -> ${FINAL_OUT_ROOT} (keep_assistant_io_images=${KEEP_ASSISTANT_IO_IMAGES}) ==="
  for attempt in $(seq 1 12); do
    if mkdir -p "${FINAL_OUT_ROOT}" \
      && rsync -a \
        "${rsync_excludes[@]}" \
        "${LOCAL_OUT}/" "${FINAL_OUT_ROOT}/" \
      && { [[ ! -f "${LOCAL_BUDGET}" ]] || cp "${LOCAL_BUDGET}" "${FINAL_OUT_ROOT}/job_budget_${JID}.json"; }; then
      echo "=== Sync succeeded on attempt ${attempt} ==="
      return 0
    fi
    echo "WARNING: Sync attempt ${attempt} failed; retrying in 20s..." >&2
    sleep 20
  done
  echo "ERROR: All 12 sync attempts failed!" >&2
  return 1
}

on_signal() {
  if [[ -n "${CHILD_PID}" ]]; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
  stop_vllm || true
  sync_back || true
  rm -rf "${LOCAL_BASE}" || true
  exit 143
}

trap 'on_signal' TERM INT

source "${ASSETS_ENV}"
cd "${REPO_ROOT}"
EFFECTIVE_IO_CAPTURE="${IO_CAPTURE:-$( [[ "${VIDEO_MODE}" == "off" ]] && echo off || echo auto )}"
echo "git_commit=${GIT_SHA} role_mode=embodied_assistant view=${SUPERVISOR_VIEW} assistant_object_interface=${ASSISTANT_OBJECT_INTERFACE} assistant_poll_interval_s=${ASSISTANT_POLL_INTERVAL_S:-0} assistant=${ASSISTANT_PROVIDER}/${ASSISTANT_MODEL} human=${HUMAN_PROVIDER}/${HUMAN_MODEL} local_vllm_model=${LOCAL_VLLM_MODEL_PATH:-none} persona=${PERSONA} tasks=${TASK_IDS} seed=${SEED} video_mode=${VIDEO_MODE} duplex_mode=${DUPLEX_MODE} io_capture=${EFFECTIVE_IO_CAPTURE} audio_device=${INTERACTIVEWORLD_AUDIO_DEVICE} n_rollouts=${N_ROLLOUTS}" \
  > "${LOCAL_OUT}/run_metadata_${JID}.txt"

if [[ -n "${LOCAL_VLLM_MODEL_PATH}" ]]; then
  mkdir -p "${LOCAL_CACHE}/vllm" "${LOCAL_CACHE}/triton" "${LOCAL_CACHE}/inductor"
  export VLLM_CACHE_ROOT="${LOCAL_CACHE}/vllm"
  export TRITON_CACHE_DIR="${LOCAL_CACHE}/triton"
  export TORCHINDUCTOR_CACHE_DIR="${LOCAL_CACHE}/inductor"
  IFS=',' read -r -a ALLOC_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
  VLLM_GPU="${VLLM_GPU:-${ALLOC_GPUS[0]}}"
  echo "=== Starting local vLLM server on GPU=${VLLM_GPU}, port=${VLLM_PORT}, model=${LOCAL_VLLM_MODEL_PATH} ==="
  env -u VLLM_ENV_DIR -u VLLM_MEM_UTIL -u VLLM_PYTHON -u VLLM_STARTUP_TIMEOUT_S \
    CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
    LD_LIBRARY_PATH="${VLLM_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${VLLM_PYTHON}" -u -m vllm.entrypoints.openai.api_server \
    --model "${LOCAL_VLLM_MODEL_PATH}" \
    --served-model-name "${LOCAL_VLLM_SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization "${VLLM_MEM_UTIL}" \
    --enforce-eager \
    --limit-mm-per-prompt '{"image": 32}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --trust-remote-code \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!

  READY=0
  MAX_WAIT_ITERS=$(( (VLLM_STARTUP_TIMEOUT_S + 1) / 2 ))
  for i in $(seq 1 "${MAX_WAIT_ITERS}"); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM server exited prematurely. Tail of ${VLLM_LOG}:" >&2
      tail -n 60 "${VLLM_LOG}" >&2 || true
      sync_back || true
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
    echo "ERROR: vLLM server timed out after ${VLLM_STARTUP_TIMEOUT_S}s. Tail of ${VLLM_LOG}:" >&2
    tail -n 60 "${VLLM_LOG}" >&2 || true
    stop_vllm || true
    sync_back || true
    exit 1
  fi
fi

if [[ "${USE_TINKER_BRIDGE}" == "1" ]]; then
  echo "=== Starting localhost Tinker Vision Bridge on port=${BRIDGE_PORT} ==="
  "${VLLM_PYTHON}" -u "${REPO_ROOT}/scripts/tinker_oai_vision_bridge.py" \
    --host 127.0.0.1 --port "${BRIDGE_PORT}" --role tinker_bridge \
    > "${BRIDGE_LOG}" 2>&1 &
  BRIDGE_PID=$!
  BRIDGE_READY=0
  for i in $(seq 1 60); do
    if ! kill -0 "${BRIDGE_PID}" 2>/dev/null; then
      echo "ERROR: Tinker Vision Bridge exited prematurely. Tail of ${BRIDGE_LOG}:" >&2
      tail -n 40 "${BRIDGE_LOG}" >&2 || true
      stop_vllm || true
      sync_back || true
      exit 1
    fi
    if curl -sSf "http://127.0.0.1:${BRIDGE_PORT}/v1/models" >/dev/null 2>&1; then
      BRIDGE_READY=1
      echo "Tinker Vision Bridge ready after ${i}s"
      break
    fi
    sleep 1
  done
  if [[ "${BRIDGE_READY}" != "1" ]]; then
    echo "ERROR: Tinker Vision Bridge timed out after 60s." >&2
    stop_vllm || true
    sync_back || true
    exit 1
  fi
fi

RC=0
env -u CUDA_VISIBLE_DEVICES /mmfs1/gscratch/krishna/dan29/bin/isaac-python-5.1 \
  "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
  --matrix "${MATRIX_JSON}" --hard-exit &
CHILD_PID=$!
wait "${CHILD_PID}" || RC=$?
CHILD_PID=""

stop_vllm || true
sync_back || RC=1
rm -rf "${LOCAL_BASE}" || true
exit "${RC}"
