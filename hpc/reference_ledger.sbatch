#!/usr/bin/env bash
set -euo pipefail
ROOT="$1"; R="$2"; PY="$3"; ACTION="$4"
cd "$ROOT"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
sha256sum -c "$R/software_SHA256SUMS.txt"
HISTORY=$(cat "$R/history_run.txt")
REGIONS=$(cat "$R/regions_run.txt")
echo "START: $(date -Is) HOST: $(hostname) ACTION: $ACTION"
run() { srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" "$PY" -u "$R/code/ledger.py" "$@"; }
case "$ACTION" in
    prepare)
        if [[ ! -f "$R/manifest.json" ]]; then
            run initialize --project-root "$ROOT" --history-run "$HISTORY" --regions-run "$REGIONS" \
                --run "$R" --config "$R/code/config.json"
        fi
        run scan --run "$R"
        ;;
    reduce) run reduce --run "$R" --index "$SLURM_ARRAY_TASK_ID" ;;
    merge) run merge --run "$R" ;;
    *) echo 'Unknown ledger action'; exit 2 ;;
esac
echo "FINISHED: $(date -Is)"
