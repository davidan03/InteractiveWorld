#!/usr/bin/env bash
#SBATCH --job-name=iw_openai_canary
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|l40|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_openai_canary_%j.log

# Runs a 2-task OpenAI canary (no local vLLM required) comparing vanilla vs.
# full-duplex (measured latency, kokoro TTS, whisper ASR, human TTS, barge-in,
# mid-walk chunking, and persona).

set -euo pipefail

set +u
source ~/.bashrc >/dev/null 2>&1 || true
set -u
export TMPDIR="${IW_TMPDIR:-/tmp}"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is unset after sourcing ~/.bashrc" >&2
  exit 1
fi

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

ASSISTANT_PROVIDER="${ASSISTANT_PROVIDER:-openai}"
ASSISTANT_MODEL="${ASSISTANT_MODEL:-gpt-6-luna}"
HUMAN_PROVIDER="${HUMAN_PROVIDER:-openai}"
HUMAN_MODEL="${HUMAN_MODEL:-gpt-6-luna}"
if [[ "${ASSISTANT_PROVIDER}" == "openai-realtime" || "${ASSISTANT_PROVIDER}" == "realtime" ]]; then
  AUDIO_TOKENIZER_MODE="${AUDIO_TOKENIZER_MODE:-passthrough}"
else
  AUDIO_TOKENIZER_MODE="${AUDIO_TOKENIZER_MODE:-whisper}"
fi
TASK_IDS="${TASK_IDS:-WATCH-103004,WATCH-106002}"
ARMS="${ARMS:-01_vanilla,02_full_duplex}"
PERSONA="${PERSONA:-speed_demon}"
FULL_DUPLEX_POLICY_MODE="${FULL_DUPLEX_POLICY_MODE-persona_audit}"
VIDEO_MODE="${VIDEO_MODE:-all}"
SEED="${SEED:-0}"
WARM_MATRIX="${WARM_MATRIX:-1}"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/openai_canary_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"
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
LOCAL_CACHE_DIR="/tmp/iw_openai_cache_${SLURM_JOB_ID:-$$}"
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

COMMON_ARGS=(
  --assistant-provider "${ASSISTANT_PROVIDER}"
  --assistant-model "${ASSISTANT_MODEL}"
  --assistant-tokens 0
  --human-provider "${HUMAN_PROVIDER}"
  --human-model "${HUMAN_MODEL}"
  --human-tokens 2048
  --gpus 0
  --seed "${SEED}"
  --video "${VIDEO_MODE}"
  --skip-release-preflight
  "${TASKS[@]}"
)

OVERALL_RC=0

run_arm() {
  local arm="$1"
  shift
  local out_dir="${OUT_ROOT}/${arm}"
  echo "=== [${arm}] git=${GIT_SHA} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL} persona=${PERSONA} seed=${SEED} out=${out_dir} ==="
  local rc=0
  env -u CUDA_VISIBLE_DEVICES "${REPO_ROOT}/launch/interactiveworld.sh" \
    "${COMMON_ARGS[@]}" \
    --run-id "openai_canary_${STAMP}_${arm}" \
    --output-dir "${out_dir}" \
    "$@" \
    "${EXTRA_ARGS[@]}" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "WARN: [${arm}] exited ${rc} (continuing remaining arms)" >&2
    OVERALL_RC=1
  fi
}

mkdir -p "${OUT_ROOT}"
echo "git_commit=${GIT_SHA} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL} persona=${PERSONA} seed=${SEED} tasks=${TASK_IDS} arms=${ARMS} video=${VIDEO_MODE}" \
  > "${OUT_ROOT}/run_metadata_${SLURM_JOB_ID:-local}.txt"

cd "${REPO_ROOT}"
if [[ "${WARM_MATRIX}" == "1" ]]; then
  IS_DRY_RUN=0
  MATRIX_EXTRA=()
  for _arg in "${EXTRA_ARGS[@]}"; do
    if [[ "${_arg}" == "--dry-run" ]]; then
      IS_DRY_RUN=1
    else
      MATRIX_EXTRA+=("${_arg}")
    fi
  done
  MATRIX_JSON="${OUT_ROOT}/arm_matrix.json"
  /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 - \
    "${MATRIX_JSON}" "${OUT_ROOT}" "${TASK_IDS}" "${ARMS}" "${STAMP}" \
    "${ASSISTANT_PROVIDER}" "${ASSISTANT_MODEL}" "${HUMAN_PROVIDER}" "${HUMAN_MODEL}" "${PERSONA}" "${FULL_DUPLEX_POLICY_MODE}" "${AUDIO_TOKENIZER_MODE}" "${VIDEO_MODE}" "${SEED}" -- "${MATRIX_EXTRA[@]}" <<'PY'
import json, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
matrix_json, out_root, task_ids_s, arms_s, stamp, a_provider, a_model, h_provider, h_model, persona, fd_policy_mode, audio_tok_mode, video_mode, seed = fixed
arm_defs = {
    "01_vanilla": ["--latency-mode", "off", "--tts-mode", "off"],
    "02_latency": ["--latency-mode", "measured", "--tts-mode", "off"],
    "02_full_duplex": [
        "--latency-mode", "measured",
        "--tts-mode", "kokoro",
        "--audio-tokenizer-mode", audio_tok_mode,
        "--human-tts",
        "--barge-in",
        "--action-chunk-s", "1.0",
        "--human-persona", persona,
        "--human-policy-mode", fd_policy_mode,
        "--save-audio-dir", f"{out_root}/02_full_duplex/audio",
    ],
    "03_full_duplex": [
        "--latency-mode", "measured",
        "--tts-mode", "kokoro",
        "--audio-tokenizer-mode", audio_tok_mode,
        "--human-tts",
        "--barge-in",
        "--action-chunk-s", "1.0",
        *(["--human-persona", persona] if persona and persona.lower() not in ("none", "off") else []),
        *(["--human-policy-mode", fd_policy_mode] if fd_policy_mode else []),
        "--save-audio-dir", f"{out_root}/03_full_duplex/audio",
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
            "--tag-prefix", f"IW_openai_canary_{stamp}_{name}_w0",
        ],
    })
spec = {
    "output_root": out_root,
    "task_ids": [t for t in task_ids_s.split(",") if t],
    "video_mode": video_mode,
    "common_argv": [
        "--assistant", "model",
        "--assistant-provider", a_provider,
        "--assistant-model", a_model,
        "--assistant-tokens", "0",
        "--human-provider", h_provider,
        "--human-model", h_model,
        "--human-tokens", "2048",
        "--active-gpu", "0",
        "--seed", seed,
        *extra,
    ],
    "arms": arms,
}
with open(matrix_json, "w", encoding="utf-8") as fh:
    json.dump(spec, fh, indent=2)
    fh.write("\n")
PY
  if [[ "${IS_DRY_RUN}" == "1" ]]; then
    /mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
      --matrix "${MATRIX_JSON}" --dry-run
    exit 0
  fi
  env -u CUDA_VISIBLE_DEVICES /mmfs1/gscratch/krishna/dan29/bin/isaac-python-5.1 \
    "${REPO_ROOT}/benchmark/evaluation/run_arm_matrix.py" \
    --matrix "${MATRIX_JSON}" --hard-exit || OVERALL_RC=$?
else
  IFS=',' read -r -a _arm_arr <<< "${ARMS}"
  for _arm in "${_arm_arr[@]}"; do
    case "${_arm}" in
      01_vanilla)
        run_arm "01_vanilla" --latency-mode off --tts-mode off
        ;;
      02_latency)
        run_arm "02_latency" --latency-mode measured --tts-mode off
        ;;
      02_full_duplex)
        run_arm "02_full_duplex" \
          --latency-mode measured \
          --tts-mode kokoro \
          --audio-tokenizer-mode whisper \
          --human-tts \
          --barge-in \
          --action-chunk-s 1.0 \
          --human-persona "${PERSONA}" \
          --human-policy-mode "${FULL_DUPLEX_POLICY_MODE}" \
          --save-audio-dir "${OUT_ROOT}/02_full_duplex/audio"
        ;;
      03_full_duplex)
        _fd_args=(
          --latency-mode measured
          --tts-mode kokoro
          --audio-tokenizer-mode whisper
          --human-tts
          --barge-in
          --action-chunk-s 1.0
          --save-audio-dir "${OUT_ROOT}/03_full_duplex/audio"
        )
        if [[ -n "${PERSONA}" && "${PERSONA,,}" != "none" && "${PERSONA,,}" != "off" ]]; then
          _fd_args+=(--human-persona "${PERSONA}")
        fi
        if [[ -n "${FULL_DUPLEX_POLICY_MODE}" ]]; then
          _fd_args+=(--human-policy-mode "${FULL_DUPLEX_POLICY_MODE}")
        fi
        run_arm "03_full_duplex" "${_fd_args[@]}"
        ;;
      *)
        echo "ERROR: unknown arm '${_arm}'" >&2
        exit 2
        ;;
    esac
  done
fi

echo ""
echo "=== OpenAI Canary Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" \
  "${OUT_ROOT}" --per-family --per-task | tee "${OUT_ROOT}/summary_${SLURM_JOB_ID:-local}.md"
exit "${OVERALL_RC}"
