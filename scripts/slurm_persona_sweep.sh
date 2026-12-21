#!/usr/bin/env bash
#SBATCH --job-name=iw_persona_sweep
#SBATCH --account=krishna
#SBATCH --partition=ckpt-all
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|l40|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_persona_sweep_%j.log

# Runs a 4-persona OpenAI full-duplex sweep (no local vLLM required) using
# --human-policy-mode=persona_audit so persona-driven deviations are audited
# instead of failing strict WATCH script-adherence checks.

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
TASK_IDS="${TASK_IDS:-WATCH-103004,WATCH-106002}"
PERSONAS="${PERSONAS:-baseline,speed_demon,defiant_novice,safety_stepper}"
HUMAN_POLICY_MODE="${HUMAN_POLICY_MODE:-persona_audit}"
ACTION_CHUNK_S="${ACTION_CHUNK_S:-1.0}"
VIDEO_MODE="${VIDEO_MODE:-failures}"
SEED="${SEED:-0}"
WARM_MATRIX="${WARM_MATRIX:-1}"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/persona_sweep_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"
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
LOCAL_CACHE_DIR="/tmp/iw_persona_cache_${SLURM_JOB_ID:-$$}"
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
  --assistant-provider openai
  --assistant-model "${ASSISTANT_MODEL}"
  --assistant-tokens 0
  --human-provider openai
  --human-model "${HUMAN_MODEL}"
  --human-tokens 2048
  --latency-mode measured
  --tts-mode kokoro
  --audio-tokenizer-mode whisper
  --human-tts
  --barge-in
  --action-chunk-s "${ACTION_CHUNK_S}"
  --human-policy-mode "${HUMAN_POLICY_MODE}"
  --gpus 0
  --seed "${SEED}"
  --video "${VIDEO_MODE}"
  --skip-release-preflight
  "${TASKS[@]}"
)

OVERALL_RC=0

run_arm() {
  local arm="$1"
  local persona="$2"
  local out_dir="${OUT_ROOT}/${arm}"
  echo "=== [${arm}] git=${GIT_SHA} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL} persona=${persona} policy=${HUMAN_POLICY_MODE} chunk=${ACTION_CHUNK_S} seed=${SEED} out=${out_dir} ==="
  local rc=0
  env -u CUDA_VISIBLE_DEVICES "${REPO_ROOT}/launch/interactiveworld.sh" \
    "${COMMON_ARGS[@]}" \
    --human-persona "${persona}" \
    --save-audio-dir "${out_dir}/audio" \
    --run-id "persona_sweep_${STAMP}_${arm}" \
    --output-dir "${out_dir}" \
    "${EXTRA_ARGS[@]}" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "WARN: [${arm}] exited ${rc} (continuing remaining arms)" >&2
    OVERALL_RC=1
  fi
}

mkdir -p "${OUT_ROOT}"
echo "git_commit=${GIT_SHA} assistant=${ASSISTANT_MODEL} human=${HUMAN_MODEL} personas=${PERSONAS} policy=${HUMAN_POLICY_MODE} chunk=${ACTION_CHUNK_S} seed=${SEED} tasks=${TASK_IDS} video=${VIDEO_MODE}" \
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
    "${MATRIX_JSON}" "${OUT_ROOT}" "${TASK_IDS}" "${PERSONAS}" "${STAMP}" \
    "${ASSISTANT_MODEL}" "${HUMAN_MODEL}" "${HUMAN_POLICY_MODE}" \
    "${ACTION_CHUNK_S}" "${VIDEO_MODE}" "${SEED}" -- "${MATRIX_EXTRA[@]}" <<'PY'
import json, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
matrix_json, out_root, task_ids_s, personas_s, stamp, a_model, h_model, policy_mode, chunk_s, video_mode, seed = fixed
task_ids = [t for t in task_ids_s.split(",") if t]
personas = [p for p in personas_s.split(",") if p]
arms = []
for idx, persona in enumerate(personas, start=1):
    arm_name = f"{idx:02d}_{persona}"
    arms.append({
        "name": arm_name,
        "extra_argv": [
            "--human-persona", persona,
            "--save-audio-dir", f"{out_root}/{arm_name}/audio",
            "--tag-prefix", f"IW_persona_sweep_{stamp}_{arm_name}_w0",
        ],
    })
spec = {
    "output_root": out_root,
    "task_ids": task_ids,
    "video_mode": video_mode,
    "common_argv": [
        "--assistant", "model",
        "--assistant-provider", "openai",
        "--assistant-model", a_model,
        "--assistant-tokens", "0",
        "--human-provider", "openai",
        "--human-model", h_model,
        "--human-tokens", "2048",
        "--latency-mode", "measured",
        "--tts-mode", "kokoro",
        "--audio-tokenizer-mode", "whisper",
        "--human-tts",
        "--barge-in",
        "--action-chunk-s", chunk_s,
        "--human-policy-mode", policy_mode,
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
  IFS=',' read -r -a _persona_arr <<< "${PERSONAS}"
  _idx=1
  for _persona in "${_persona_arr[@]}"; do
    [[ -z "${_persona}" ]] && continue
    _arm="$(printf "%02d_%s" "${_idx}" "${_persona}")"
    run_arm "${_arm}" "${_persona}"
    _idx=$((_idx + 1))
  done
fi

echo ""
echo "=== Persona Sweep Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" \
  "${OUT_ROOT}" --per-family --per-task | tee "${OUT_ROOT}/summary_${SLURM_JOB_ID:-local}.md"
exit "${OVERALL_RC}"
