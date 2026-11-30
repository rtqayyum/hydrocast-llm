#!/usr/bin/env bash
set -euo pipefail
ROOT="${HC_PROJECT_ROOT:-$HOME/hpc/hydrocast-llm}"
cd "$ROOT"
R=$(cat results/reference_regions_latest.txt)
J=$(cat "$R/job.txt")
[[ "$J" =~ ^[0-9]+$ ]]
echo "TIME: $(date -Is)"
echo "RUN: $R"
sacct -X -j "$J" --format=JobID,JobName,State,Elapsed,AllocCPUS,ExitCode || true
for F in "regions_${J}.out" "regions_${J}.err" summary.json failure.json; do
    if [[ -f "$R/$F" ]]; then
        echo "========== $F =========="
        if [[ "$F" == *.out ]]; then tail -8 "$R/$F"; else cat "$R/$F"; fi
        echo
    fi
done
if [[ -f "$R/region_constituent_presence.csv" ]]; then
    echo '========== FIRST REGIONAL PRESENCE ROWS =========='
    head -16 "$R/region_constituent_presence.csv"
fi
if [[ -f "$R/failure.json" && -f "$R/reference_inventory.json" ]]; then
    echo '========== AVAILABLE REFERENCE FORMATS =========='
    head -100 "$R/reference_inventory.json"
fi
