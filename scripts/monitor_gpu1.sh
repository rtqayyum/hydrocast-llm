#!/usr/bin/env bash
# Read-only small-file monitor; never loads models or arrays on login nodes.
set -u
ROOT="$HOME/hpc/hydrocast-llm-gpu"
F=$(find "$ROOT" -maxdepth 1 -type f -name 'campaign_*_jobs.tsv' -printf '%T@ %p\n' 2>/dev/null |
    sort -nr | head -1 | cut -d' ' -f2-)
if [[ -z "$F" ]]; then echo 'No GPU campaign record yet.'; exit 0; fi
R=$(awk '$1=="run"{print $2}' "$F")
IDS=$(awk '$1!="run" && $2 ~ /^[0-9]+$/ {print $2}' "$F" | paste -sd, -)
COPY=$(awk '$1=="preparation"{print $2}' "$F")
GLOBAL=$(awk '$1=="global"{print $2}' "$F")
REGIONAL=$(awk '$1=="regional"{print $2}' "$F")
date; echo "GPU WORKSPACE: $R"
echo '========== GPU JOBS =========='; cat "$F"
sacct -X -j "$IDS" --format=JobID%22,JobName%22,State,Elapsed,AllocCPUS,ExitCode
echo '========== PREPARATION =========='
P="$ROOT/logs/copy_${COPY}.out"; [[ ! -f "$P" ]] || tail -5 "$P"
echo '========== CURRENT PROGRESS =========='
P="$R/progress.json"; [[ ! -f "$P" ]] || cat "$P"
for S in 42 123 2026; do
    echo "========== GLOBAL SEED $S =========="
    P="$R/global_seed${S}/progress.json"; [[ ! -f "$P" ]] || cat "$P"
    P="$R/global_seed${S}/validation_progress.json"; [[ ! -f "$P" ]] || tail -10 "$P"
    P="$R/global_seed${S}/epochs.jsonl"; [[ ! -f "$P" ]] || tail -1 "$P"
    [[ ! -f "$R/global_before_regional/seed${S}/archive.json" ]] || echo 'JOINT GLOBAL COPY PRESERVED'
done
echo '========== LATEST TRAINING OUTPUT =========='
for P in "$ROOT"/logs/global_${GLOBAL}_*.out "$ROOT"/logs/regional_${REGIONAL}_*.out; do
    [[ -f "$P" ]] || continue
    echo "--- $(basename "$P") ---"; tail -2 "$P"
done
echo '========== NONEMPTY ERRORS =========='
for P in "$ROOT/logs/copy_${COPY}.err" "$ROOT"/logs/global_${GLOBAL}_*.err "$ROOT"/logs/regional_${REGIONAL}_*.err; do
    [[ -s "$P" ]] || continue
    echo "--- $(basename "$P") ---"; tail -5 "$P"
done
