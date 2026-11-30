#!/usr/bin/env bash
set -euo pipefail
ROOT="$1"
R="$2"
PY="$3"
cd "$ROOT"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${SLURM_JOB_ID:?Submit this script through Slurm}"
sha256sum -c "$R/software_SHA256SUMS.txt"
HISTORY=$(cat "$R/history_run.txt")
echo "START: $(date -Is) HOST: $(hostname)"
"$PY" -u "$R/code/geography.py" --project-root "$ROOT" --history-run "$HISTORY" --run "$R"
echo "FINISHED: $(date -Is)"
