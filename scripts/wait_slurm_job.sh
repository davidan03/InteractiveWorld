#!/usr/bin/env bash
# Blocks silently until a Slurm job reaches a terminal state (COMPLETED, FAILED,
# CANCELLED, TIMEOUT, OUT_OF_MEMORY, NODE_FAIL, PREEMPTED), then prints sacct
# summary and the tail of its log file.

set -euo pipefail

JOB_ID="${1:?usage: wait_slurm_job.sh <job_id> [log_path]}"
LOG_PATH="${2:-}"
POLL_S="${POLL_S:-30}"

while true; do
  state="$(sacct -j "${JOB_ID}" -n -X -o State 2>/dev/null | awk 'NR==1 {print $1}' || true)"
  case "${state}" in
    COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)
      echo "=== Slurm job ${JOB_ID} terminated: ${state} ==="
      sacct -j "${JOB_ID}" -X --format=JobID,JobName%20,Partition,State,ExitCode,Elapsed,NodeList
      if [[ -n "${LOG_PATH}" && -f "${LOG_PATH}" ]]; then
        echo "=== Tail of ${LOG_PATH} ==="
        tail -n 60 "${LOG_PATH}"
      fi
      exit 0
      ;;
  esac
  sleep "${POLL_S}"
done
