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
"$PY" -c 'import numpy, pandas; print("LEDGER_ENVIRONMENT:", numpy.__version__, pandas.__version__)'
mkdir -p "$ROOT/results"
exec 9>"$ROOT/results/.reference_ledger_submit.lock"
flock -n 9 || { echo 'A ledger submission is already in progress.'; exit 1; }
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -E '^hc_weekly_' >/dev/null; then
    echo 'A weekly-ledger job is active; nothing submitted.'
    exit 1
fi
CONCURRENCY="${HC_LEDGER_CONCURRENCY:-32}"
[[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]] && (( CONCURRENCY <= 64 )) || {
    echo 'HC_LEDGER_CONCURRENCY must be 1..64'; exit 1;
}
if [[ -n "${HC_LEDGER_RESUME_RUN:-}" ]]; then
    R="$HC_LEDGER_RESUME_RUN"
    "$PY" - "$ROOT" "$R" <<'PY'
import json, sys
from pathlib import Path
root, r = map(lambda x: Path(x).resolve(), sys.argv[1:])
if r.parent != root / 'results' or not (r / 'code/run.sbatch').is_file():
    raise SystemExit('Resume requires an existing PROJECT/results ledger run')
if (r / 'summary.json').exists():
    raise SystemExit('Ledger already complete; nothing submitted')
if 'python-float-cache-roundtrip-v1' not in (r / 'code/ledger.py').read_text():
    raise SystemExit('Legacy cache-parser run: use submit_ledger_numeric_recovery.sh; do not rescan')
PY
    sha256sum -c "$R/software_SHA256SUMS.txt"
else
    HISTORY=$(cat "$ROOT/results/reference_history_latest.txt")
    REGIONS=$(cat "$ROOT/results/reference_regions_latest.txt")
    "$PY" - "$ROOT" "$HISTORY" "$REGIONS" <<'PY'
import json, sys
from pathlib import Path
root, h, g = map(lambda x: Path(x).resolve(), sys.argv[1:])
if h.parent != root / 'results' or g.parent != root / 'results':
    raise SystemExit('Input runs must be PROJECT/results children')
if json.loads((h / 'summary.json').read_text())['status'] != 'full_history_metadata_complete':
    raise SystemExit('Incomplete historical scan')
r = json.loads((g / 'summary.json').read_text())
if r['status'] != 'regional_presence_complete' or Path(r['history_run']).resolve() != h:
    raise SystemExit('Incomplete or mismatched regional mapping')
print('LEDGER_SOURCE_RUNS_VERIFIED')
PY
    R=$(mktemp -d "$ROOT/results/reference_ledger_XXXXXX")
    mkdir "$R/code"
    "$PY" "$CODE/scripts/ledger_numeric_recovery.py" patch "$CODE/src/hydrocast/ledger.py" "$R/code/ledger.py"
    cp "$CODE/configs/raw_exact_weekly.json" "$R/code/config.json"
    cp "$CODE/hpc/reference_ledger.sbatch" "$R/code/run.sbatch"
    printf '%s\n' "$HISTORY" > "$R/history_run.txt"
    printf '%s\n' "$REGIONS" > "$R/regions_run.txt"
    "$PY" -m py_compile "$R/code/ledger.py"
    bash -n "$R/code/run.sbatch"
    sha256sum "$R/code/ledger.py" "$R/code/config.json" "$R/code/run.sbatch" \
        "$R/history_run.txt" "$R/regions_run.txt" > "$R/software_SHA256SUMS.txt"
    git -C "$CODE" rev-parse HEAD > "$R/source_revision.txt" 2>/dev/null || \
        echo 'unavailable; content hashes recorded' > "$R/source_revision.txt"
fi
TOTAL=$("$PY" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(len(c["core_constituents"])*c["station_buckets"])' "$R/code/config.json")
[[ "$TOTAL" =~ ^[1-9][0-9]*$ ]]
printf '%s\n' "$R" > "$ROOT/results/reference_ledger_latest.txt.tmp"
mv "$ROOT/results/reference_ledger_latest.txt.tmp" "$ROOT/results/reference_ledger_latest.txt"
submit() {
    local LABEL="$1" J
    shift
    J=$(sbatch --parsable "$@") || return 1
    J=${J%%;*}
    [[ "$J" =~ ^[0-9]+$ ]] || { echo 'Unexpected sbatch result; inspect existing jobs before retry.' >&2; return 1; }
    printf '%s %s\n' "$LABEL" "$J" >> "$R/jobs.txt"
    echo "SUBMITTED: $LABEL $J" >&2
    printf '%s\n' "$J"
}
COMMON=(--partition=longq --qos=limit --nodes=1 --ntasks=1)
P=$(submit raw_scan "${COMMON[@]}" --job-name=hc_weekly_scan --cpus-per-task=4 --mem=16G --time=08:00:00 \
    --output="$R/scan_%j.out" --error="$R/scan_%j.err" "$R/code/run.sbatch" "$ROOT" "$R" "$PY" prepare)
Q=$(submit daily_weekly "${COMMON[@]}" --job-name=hc_weekly_reduce --cpus-per-task=2 --mem=8G --time=04:00:00 \
    --array="0-$((TOTAL-1))%$CONCURRENCY" --dependency="afterok:$P" --kill-on-invalid-dep=yes \
    --output="$R/reduce_%A_%a.out" --error="$R/reduce_%A_%a.err" "$R/code/run.sbatch" "$ROOT" "$R" "$PY" reduce)
F=$(submit reconciliation "${COMMON[@]}" --job-name=hc_weekly_merge --cpus-per-task=4 --mem=8G --time=01:00:00 \
    --dependency="afterok:$Q" --kill-on-invalid-dep=yes --output="$R/merge_%j.out" --error="$R/merge_%j.err" \
    "$R/code/run.sbatch" "$ROOT" "$R" "$PY" merge)
echo 'RAW_EXACT_WEEKLY_PIPELINE_SUBMITTED'
echo "RUN: $R"
echo "REDUCTION TASKS: $TOTAL; MAXIMUM CONCURRENT: $CONCURRENCY"
echo 'Full history, ten core targets. No model fitting, normalization, or test scoring.'
squeue -j "$P,$Q,$F" || true
