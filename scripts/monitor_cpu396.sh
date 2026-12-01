#!/usr/bin/env bash
# Read-only status/log display. No training or Python on the login node.
set -u
ROOT="$HOME/hpc/hydrocast-llm"
F=$(find "$ROOT/results" -maxdepth 1 -type f -name 'cpu396_*_jobs.tsv' -printf '%T@ %p\n' |
    sort -nr | head -1 | cut -d' ' -f2-)
if [[ -z "$F" ]]; then echo 'No CPU396 continuation record found.'; exit 0; fi
IDS=$(awk '{print $2}' "$F" | paste -sd, -)
COPY=$(awk '$1=="snapshot"{print $2}' "$F")
BENCH=$(awk '$1=="benchmark"{print $2}' "$F")
GLOBAL=$(awk '$1=="global"{print $2}' "$F")
R="$ROOT/results/reference_gpt2_cpu396_${COPY}"
date
echo '========== NEW JOBS =========='; cat "$F"
sacct -X -j "$IDS" --format=JobID%20,JobName%23,State,Elapsed,AllocCPUS,ExitCode
if [[ ! -f "$R/handoff_complete.json" ]]; then
    echo '========== ORIGINAL JOBS (handoff not completed) =========='
    squeue -j 3129358,3129359,3129360 -o '%.20i %.22j %.12T %.12M %.6C %R' || true
fi
echo '========== CHECKPOINT / HANDOFF PROGRESS =========='
for P in "$ROOT/logs/hc_cpu396_copy_${COPY}.out" "$ROOT/logs/hc_cpu396_bench_${BENCH}.out"; do
    [[ ! -f "$P" ]] || tail -4 "$P"
done
echo '========== GLOBAL TRAINING =========='
for SEED in 42 123 2026; do
    echo "--- seed $SEED ---"
    P="$R/global_seed${SEED}/progress.json"
    if [[ -f "$P" ]]; then cat "$P"; else echo 'Continuation has not logged a training batch yet.'; fi
    P="$R/global_seed${SEED}/epochs.jsonl"
    [[ ! -f "$P" ]] || tail -1 "$P"
    P="$R/global_before_regional/seed${SEED}/archive.json"
    [[ ! -f "$P" ]] || echo 'PRE-REGIONAL GLOBAL COPY PRESERVED'
done
echo '========== LATEST GLOBAL LOGS =========='
for P in "$ROOT"/logs/hc_cpu396_global_${GLOBAL}_*.out; do
    [[ -f "$P" ]] || continue
    echo "--- $(basename "$P") ---"; tail -2 "$P"
done
