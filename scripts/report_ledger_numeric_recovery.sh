#!/usr/bin/env bash
set -euo pipefail
ROOT="${HC_PROJECT_ROOT:-$HOME/hpc/hydrocast-llm}"
R=$(cat "$ROOT/results/reference_ledger_recovery_latest.txt")
PY="${HC_PYTHON:-$ROOT/.venv-ml-cpu-py39/bin/python}"
IDS=$(awk 'NF==2 && $2 ~ /^[0-9]+$/ {print $2}' "$R/jobs.txt" | paste -sd, -)
test -n "$IDS"
echo "TIME: $(date -Is)"
echo "RUN: $R"
squeue -j "$IDS" || true
sacct -X -j "$IDS" --format=JobID%22,JobName%20,State,Elapsed,ExitCode || true
"$PY" - "$R" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
a = json.loads((r / 'numeric_recovery.json').read_text())
print('COMPLETED PARTITIONS:', len(list((r / 'reduced').glob('*/summary.json'))), '/', a['all_partitions_rebuilt'])
print('PARENT PRESERVED:', a['parent_run'])
print('PILOT INDICES:', a['pilot_indices'])
print('RAW RESCAN:', a['raw_archive_rescanned'])
PY
for F in "$R"/pilot_*.out "$R"/merge_*.out; do
    [[ -f "$F" ]] || continue
    echo "--- $(basename "$F") ---"
    tail -3 "$F"
done
for F in summary.json core_reconstruction.csv; do
    if [[ -f "$R/$F" ]]; then echo "========== $F =========="; cat "$R/$F"; echo; fi
done
echo '========== CURRENT RECOVERY ERRORS (FIRST SIX LOGS) =========='
N=0
for F in "$R"/*.err; do
    [[ -s "$F" ]] || continue
    echo "--- $F ---"
    tail -15 "$F"
    N=$((N+1))
    if (( N >= 6 )); then break; fi
done
