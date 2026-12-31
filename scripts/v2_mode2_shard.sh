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

REPO_ROOT="${REPO_ROOT:-/mmfs1/gscratch/krishna/dan29/interaction-models}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

export ASSISTANT_PROVIDER="${ASSISTANT_PROVIDER:-openai}"
export ASSISTANT_MODEL="${ASSISTANT_MODEL:?ASSISTANT_MODEL required}"
export HUMAN_PROVIDER="${HUMAN_PROVIDER:-openai}"
export HUMAN_MODEL="${HUMAN_MODEL:?HUMAN_MODEL required}"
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

if [[ "${DRY_RUN}" != "1" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is unset after sourcing ~/.bashrc" >&2
  exit 1
fi

JID="${SLURM_JOB_ID:-local_$$}"
LOCAL_BASE="/tmp/iw_m2_${JID}"
LOCAL_OUT="${LOCAL_BASE}/out"
LOCAL_CACHE="${LOCAL_BASE}/cache"
LOCAL_BUDGET="${LOCAL_BASE}/job_budget_${JID}.json"
MATRIX_JSON="${LOCAL_BASE}/arm_matrix.json"

mkdir -p "${LOCAL_OUT}"

/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 - \
  "${MATRIX_JSON}" "${LOCAL_OUT}" "${TASK_IDS}" "${STAMP}" \
  "${ASSISTANT_PROVIDER}" "${ASSISTANT_MODEL}" \
  "${HUMAN_PROVIDER}" "${HUMAN_MODEL}" \
  "${SUPERVISOR_VIEW}" "${ASSISTANT_OBJECT_INTERFACE}" "${ASSISTANT_POLL_INTERVAL_S}" "${PERSONA}" "${HUMAN_POLICY_MODE}" \
  "${VIDEO_MODE}" "${SEED}" -- "${PASS_ARGS[@]}" <<'PY'
import json, math, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
(
    matrix_json, out_root, task_ids_s, stamp,
    a_prov, a_mod, h_prov, h_mod,
    sup_view, a_obj_iface, a_poll_s, persona, h_pol, video_mode, seed
) = fixed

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

common = [
    "--assistant", "model",
    "--assistant-provider", a_prov,
    "--assistant-model", a_mod,
    "--assistant-tokens", "0",
    "--human-policy", "model",
    "--human-provider", h_prov,
    "--human-model", h_mod,
    "--human-tokens", "2048",
    "--human-frame-cap", "8",
    "--active-gpu", "0",
    "--seed", seed,
    *extra,
]

arms = [{
    "name": "01_mode2_embodied",
    "extra_argv": [
        "--role-mode", "embodied_assistant",
        "--supervisor-view", sup_view,
        "--assistant-object-interface", a_obj_iface,
        *poll_args,
        "--latency-mode", "measured",
        "--tts-mode", "kokoro",
        "--audio-tokenizer-mode", "whisper",
        "--whisper-model", "small.en",
        "--tts-pronunciation-mode", "spell_acronyms",
        "--asr-normalize-acronyms",
        "--human-tts",
        "--barge-in",
        "--action-chunk-s", "1.0",
        "--manip-chunk-s", "0.5",
        "--streaming-speech",
        "--simultaneous-talk-over",
        "--assistant-stream-ttft",
        "--assistant-latest-frame-max-side", "1024",
        "--max-sim-time-s", "0.0",
        *persona_args,
        *policy_args,
        "--save-audio-dir", f"{out_root}/01_mode2_embodied/audio",
        "--tag-prefix", f"IW_m2_{stamp}_01_mode2_embodied_w0",
    ],
}]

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

mux_av() {
  local arm_dir="${LOCAL_OUT}/01_mode2_embodied"
  if [[ -d "${arm_dir}/videos" ]]; then
    echo "=== Muxing synced audio+video in ${arm_dir} ==="
    /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/mux_episode_av.py" \
      --arm-dir "${arm_dir}" || echo "WARNING: mux_episode_av.py exited non-zero" >&2
  fi
}

sync_back() {
  if [[ "${SYNCED}" == "1" ]]; then
    return 0
  fi
  SYNCED=1
  mux_av || true
  echo "=== Syncing ${LOCAL_OUT} -> ${FINAL_OUT_ROOT} (keeping videos/, videos_av/, *_io/ JSON & text logs, human_turn*.png) ==="
  for attempt in $(seq 1 12); do
    if mkdir -p "${FINAL_OUT_ROOT}" \
      && rsync -a \
        --exclude='audio/' \
        --exclude='*_io/turn*_img*.png' \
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
  sync_back || true
  rm -rf "${LOCAL_BASE}" || true
  exit 143
}

trap 'on_signal' TERM INT

source "${ASSETS_ENV}"
cd "${REPO_ROOT}"
echo "git_commit=${GIT_SHA} role_mode=embodied_assistant view=${SUPERVISOR_VIEW} assistant=${ASSISTANT_PROVIDER}/${ASSISTANT_MODEL} human=${HUMAN_PROVIDER}/${HUMAN_MODEL} persona=${PERSONA} tasks=${TASK_IDS} seed=${SEED}" \
  > "${LOCAL_OUT}/run_metadata_${JID}.txt"

RC=0
env -u CUDA_VISIBLE_DEVICES /mmfs1/gscratch/krishna/dan29/bin/isaac-python-5.1 \
  "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
  --matrix "${MATRIX_JSON}" --hard-exit &
CHILD_PID=$!
wait "${CHILD_PID}" || RC=$?
CHILD_PID=""

sync_back || RC=1
rm -rf "${LOCAL_BASE}" || true
exit "${RC}"
