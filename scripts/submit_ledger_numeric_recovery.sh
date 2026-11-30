#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="${HC_PROJECT_ROOT:-$HOME/hpc/hydrocast-llm}"
ROOT="$(cd "$ROOT" && pwd -P)"
PY="${HC_PYTHON:-$ROOT/.venv-ml-cpu-py39/bin/python}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
for CMD in sbatch squeue flock sha256sum; do command -v "$CMD" >/dev/null; done
test -x "$PY"
mkdir -p "$ROOT/results"
exec 9>"$ROOT/results/.reference_ledger_submit.lock"
flock -n 9 || { echo 'Another ledger submission is in progress.'; exit 1; }
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -E '^hc_weekly_' >/dev/null; then
    echo 'An existing weekly-ledger job is active. Nothing submitted.'
    exit 1
fi
CONCURRENCY="${HC_LEDGER_CONCURRENCY:-32}"
[[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]] && (( CONCURRENCY <= 64 )) || {
    echo 'HC_LEDGER_CONCURRENCY must be 1..64'; exit 1;
}
PARENT="${HC_LEDGER_RECOVERY_PARENT:-$(cat "$ROOT/results/reference_ledger_latest.txt")}"
sha256sum -c "$PARENT/software_SHA256SUMS.txt"
R=$(mktemp -d "$ROOT/results/reference_ledger_recovery_XXXXXX")
"$PY" "$CODE/scripts/ledger_numeric_recovery.py" fork \
    --root "$ROOT" --parent "$PARENT" --out "$R" --code "$CODE"
"$PY" -m py_compile "$R/code/ledger.py"
bash -n "$R/code/run.sbatch"
git -C "$CODE" rev-parse HEAD > "$R/recovery_source_revision.txt"
sha256sum "$R/code/ledger.py" "$R/code/config.json" "$R/code/run.sbatch" \
    "$R/history_run.txt" "$R/regions_run.txt" "$R/numeric_recovery.json" \
    "$R/manifest.json" "$R/scan.json" "$R/pilot_array.txt" "$R/remaining_array.txt" \
    > "$R/software_SHA256SUMS.txt"
PILOTS=$(cat "$R/pilot_array.txt")
OTHERS=$(cat "$R/remaining_array.txt")
[[ "$PILOTS" =~ ^[0-9,-]+$ && "$OTHERS" =~ ^[0-9,-]+$ ]]
printf '%s\n' "$R" > "$ROOT/results/reference_ledger_latest.txt.tmp"
mv "$ROOT/results/reference_ledger_latest.txt.tmp" "$ROOT/results/reference_ledger_latest.txt"
printf '%s\n' "$R" > "$ROOT/results/reference_ledger_recovery_latest.txt"
submit() {
    local LABEL="$1" J
    shift
    J=$(sbatch --parsable "$@") || return 1
    J=${J%%;*}
    [[ "$J" =~ ^[0-9]+$ ]] || { echo 'Unexpected sbatch output; inspect jobs before retry.' >&2; return 1; }
    printf '%s %s\n' "$LABEL" "$J" >> "$R/jobs.txt"
    echo "SUBMITTED: $LABEL $J" >&2
    printf '%s\n' "$J"
}
COMMON=(--partition=longq --qos=limit --nodes=1 --ntasks=1)
P=$(submit numeric_pilot "${COMMON[@]}" --job-name=hc_weekly_pilot \
    --cpus-per-task=2 --mem=8G --time=04:00:00 --array="$PILOTS%2" \
    --output="$R/pilot_%A_%a.out" --error="$R/pilot_%A_%a.err" \
    "$R/code/run.sbatch" "$ROOT" "$R" "$PY" reduce)
Q=$(submit corrected_reductions "${COMMON[@]}" --job-name=hc_weekly_reduce \
    --cpus-per-task=2 --mem=8G --time=04:00:00 --array="$OTHERS%$CONCURRENCY" \
    --dependency="afterok:$P" --kill-on-invalid-dep=yes \
    --output="$R/reduce_%A_%a.out" --error="$R/reduce_%A_%a.err" \
    "$R/code/run.sbatch" "$ROOT" "$R" "$PY" reduce)
F=$(submit reconciliation "${COMMON[@]}" --job-name=hc_weekly_merge \
    --cpus-per-task=4 --mem=8G --time=01:00:00 \
    --dependency="afterok:$Q" --kill-on-invalid-dep=yes \
    --output="$R/merge_%j.out" --error="$R/merge_%j.err" \
    "$R/code/run.sbatch" "$ROOT" "$R" "$PY" merge)
echo 'NUMERIC_LEDGER_RECOVERY_SUBMITTED'
echo "RUN: $R"
echo "PARENT PRESERVED: $PARENT"
echo "PILOT TASKS: $PILOTS; remaining concurrency: $CONCURRENCY"
echo 'No source rescan. All derived partitions rebuilt. No scientific-policy change.'
squeue -j "$P,$Q,$F" || true
