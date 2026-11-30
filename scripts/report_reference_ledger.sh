#!/usr/bin/env bash
set -euo pipefail
ROOT="${HC_PROJECT_ROOT:-$HOME/hpc/hydrocast-llm}"
cd "$ROOT"
R=$(cat results/reference_ledger_latest.txt)
IDS=$(awk 'NF==2 && $2 ~ /^[0-9]+$/ {print $2}' "$R/jobs.txt" | paste -sd, -)
test -n "$IDS"
echo "TIME: $(date -Is)"
echo "RUN: $R"
squeue -j "$IDS" -o '%.20i %.20j %.10T %.12M %.6C %R' || true
sacct -X -j "$IDS" --format=JobID%24,JobName%20,State,Elapsed,ExitCode || true
echo '========== COMPLETED DAILY/WEEKLY PARTITIONS =========='
find "$R/reduced" -name summary.json 2>/dev/null | wc -l || true
for F in "$R"/scan_*.out "$R"/merge_*.out; do
    [[ -f "$F" ]] || continue
    echo "--- $(basename "$F") ---"
    tail -3 "$F"
done
for F in summary.json core_reconstruction.csv; do
    [[ -f "$R/$F" ]] || continue
    echo "========== $F =========="
    cat "$R/$F"
    echo
done
echo '========== ERRORS =========='
for F in "$R"/*.err "$R"/failure_*.json; do
    [[ -s "$F" ]] || continue
    echo "--- $F ---"
    tail -12 "$F"
done
