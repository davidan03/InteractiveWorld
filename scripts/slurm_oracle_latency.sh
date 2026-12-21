#!/usr/bin/env bash
#SBATCH --job-name=iw_oracle_latency
#SBATCH --account=krishna
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mmfs1/gscratch/krishna/dan29/logs/iw_oracle_latency_%j.log

# Runs --assistant-control oracle-verbal (no vLLM needed, scripted Human) across
# 5 WATCH Prevention tasks and 4 latency arms to measure pure latency sensitivity.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
ASSETS_ENV="/mmfs1/gscratch/krishna/dan29/interactiveworld-assets/env.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
OUT_ROOT="${OUT_ROOT:-/mmfs1/gscratch/krishna/dan29/runs/oracle_latency_${STAMP}_${GIT_SHA}_job${SLURM_JOB_ID:-local}}"
SEED="${SEED:-0}"
TASK_IDS="${TASK_IDS:-WATCH-103004,WATCH-106002,WATCH-108002,WATCH-16003,WATCH-16005}"
ARMS="${ARMS:-01_oracle_vanilla,02_oracle_fixed2s,03_oracle_fixed8s,04_oracle_tts_est}"
VIDEO_MODE="${VIDEO_MODE:-off}"
WARM_MATRIX="${WARM_MATRIX:-1}"
EXTRA_ARGS=("$@")

export PATH="/mmfs1/gscratch/krishna/dan29/bin:/mmfs1/sw/miniforge3/25.9.1-0/bin:${PATH}"
export HF_HOME="/mmfs1/gscratch/krishna/dan29/hf"
export HF_HUB_OFFLINE=1
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
export PYTHONUNBUFFERED=1
LOCAL_CACHE_DIR="/tmp/iw_oracle_cache_${SLURM_JOB_ID:-$$}"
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
export FASTER_WHISPER_CACHE="${FASTER_WHISPER_CACHE:-/mmfs1/gscratch/krishna/dan29/hf/faster-whisper}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
source "${ASSETS_ENV}"

TASKS=()
IFS=',' read -r -a _task_arr <<< "${TASK_IDS}"
for _tid in "${_task_arr[@]}"; do
  [[ -n "${_tid}" ]] && TASKS+=(--task-id "${_tid}")
done

COMMON_ARGS=(
  --assistant-control oracle-verbal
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
  echo "=== [${arm}] git=${GIT_SHA} seed=${SEED} out=${out_dir} ==="
  local rc=0
  env -u CUDA_VISIBLE_DEVICES "${REPO_ROOT}/launch/interactiveworld.sh" \
    "${COMMON_ARGS[@]}" \
    --run-id "oracle_${STAMP}_${arm}" \
    --output-dir "${out_dir}" \
    "$@" \
    "${EXTRA_ARGS[@]}" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "WARN: [${arm}] exited ${rc} (continuing remaining arms)" >&2
    OVERALL_RC=1
  fi
}

mkdir -p "${OUT_ROOT}"
echo "git_commit=${GIT_SHA} seed=${SEED} tasks=${TASK_IDS} arms=${ARMS} video=${VIDEO_MODE}" \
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
    "${MATRIX_JSON}" "${OUT_ROOT}" "${TASK_IDS}" "${ARMS}" "${STAMP}" "${SEED}" "${VIDEO_MODE}" \
    -- "${MATRIX_EXTRA[@]}" <<'PY'
import json, sys
argv = sys.argv[1:]
sep = argv.index("--")
fixed, extra = argv[:sep], argv[sep + 1:]
matrix_json, out_root, task_ids_s, arms_s, stamp, seed, video_mode = fixed
arm_defs = {
    "01_oracle_vanilla": ["--latency-mode", "off", "--tts-mode", "off"],
    "02_oracle_fixed2s": ["--latency-mode", "fixed", "--fixed-latency-s", "2.0", "--tts-mode", "off"],
    "03_oracle_fixed8s": ["--latency-mode", "fixed", "--fixed-latency-s", "8.0", "--tts-mode", "off"],
    "04_oracle_tts_est": ["--latency-mode", "fixed", "--fixed-latency-s", "1.0", "--tts-mode", "estimated"],
    "05_oracle_kokoro_whisper": [
        "--latency-mode", "fixed", "--fixed-latency-s", "1.0",
        "--tts-mode", "kokoro", "--audio-tokenizer-mode", "whisper", "--human-tts",
        "--save-audio-dir", f"{out_root}/05_oracle_kokoro_whisper/audio",
    ],
    "06_oracle_chunk1s": [
        "--latency-mode", "fixed", "--fixed-latency-s", "0.5",
        "--action-chunk-s", "1.0", "--tts-mode", "off",
    ],
    "07_oracle_full_duplex": [
        "--latency-mode", "fixed", "--fixed-latency-s", "1.0",
        "--tts-mode", "kokoro", "--audio-tokenizer-mode", "whisper", "--human-tts",
        "--barge-in", "--action-chunk-s", "1.0",
        "--save-audio-dir", f"{out_root}/07_oracle_full_duplex/audio",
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
            "--tag-prefix", f"IW_oracle_{stamp}_{name}_w0",
        ],
    })
spec = {
    "output_root": out_root,
    "task_ids": [t for t in task_ids_s.split(",") if t],
    "video_mode": video_mode,
    "common_argv": [
        "--assistant", "oracle-verbal",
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
      01_oracle_vanilla)
        run_arm "01_oracle_vanilla" --latency-mode off --tts-mode off
        ;;
      02_oracle_fixed2s)
        run_arm "02_oracle_fixed2s" --latency-mode fixed --fixed-latency-s 2.0 --tts-mode off
        ;;
      03_oracle_fixed8s)
        run_arm "03_oracle_fixed8s" --latency-mode fixed --fixed-latency-s 8.0 --tts-mode off
        ;;
      04_oracle_tts_est)
        run_arm "04_oracle_tts_est" --latency-mode fixed --fixed-latency-s 1.0 --tts-mode estimated
        ;;
      05_oracle_kokoro_whisper)
        run_arm "05_oracle_kokoro_whisper" \
          --latency-mode fixed --fixed-latency-s 1.0 \
          --tts-mode kokoro --audio-tokenizer-mode whisper --human-tts \
          --save-audio-dir "${OUT_ROOT}/05_oracle_kokoro_whisper/audio"
        ;;
      06_oracle_chunk1s)
        run_arm "06_oracle_chunk1s" \
          --latency-mode fixed --fixed-latency-s 0.5 \
          --action-chunk-s 1.0 --tts-mode off
        ;;
      07_oracle_full_duplex)
        run_arm "07_oracle_full_duplex" \
          --latency-mode fixed --fixed-latency-s 1.0 \
          --tts-mode kokoro --audio-tokenizer-mode whisper --human-tts \
          --barge-in --action-chunk-s 1.0 \
          --save-audio-dir "${OUT_ROOT}/07_oracle_full_duplex/audio"
        ;;
      *)
        echo "ERROR: unknown arm '${_arm}'" >&2
        exit 2
        ;;
    esac
  done
fi

echo ""
echo "=== Oracle Latency Summary ==="
/mmfs1/sw/miniforge3/25.9.1-0/bin/python3 "${REPO_ROOT}/scripts/summarize_ablation.py" \
  "${OUT_ROOT}" --per-family --per-task | tee "${OUT_ROOT}/summary_${SLURM_JOB_ID:-local}.md"
exit "${OVERALL_RC}"
