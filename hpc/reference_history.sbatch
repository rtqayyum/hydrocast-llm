#!/usr/bin/env bash
set -euo pipefail
RUN=${1:?run directory required}
ACTION=${2:?action required}
PY=${3:?Python path required}
PROJECT=${4:?project root required}
cd "$PROJECT"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c "$RUN/software_SHA256SUMS.txt"
echo "START: $(date -Iseconds) HOST: $(hostname) ACTION: $ACTION"
case "$ACTION" in
  scan)
    exec 9>"$RUN/scan.lock"
    flock -n 9 || { echo 'Another scan is already active'; exit 1; }
    if [[ ! -f "$RUN/manifest.json" ]]; then
      "$PY" -u "$RUN/code/history.py" initialize --run "$RUN" \
        --project-root "$PROJECT" --config "$RUN/code/full_history.json"
    fi
    "$PY" -u "$RUN/code/history.py" scan --run "$RUN"
    ;;
  coverage)
    I=${SLURM_ARRAY_TASK_ID:?array task ID required}
    exec 9>"$RUN/coverage_${I}.lock"
    flock -n 9 || { echo 'This coverage task is already active'; exit 1; }
    "$PY" -u "$RUN/code/history.py" coverage --run "$RUN" --index "$I"
    ;;
  merge)
    "$PY" -u "$RUN/code/history.py" merge --run "$RUN"
    ;;
  *) echo "Unknown action: $ACTION"; exit 2 ;;
esac
echo "FINISHED: $(date -Iseconds)"
