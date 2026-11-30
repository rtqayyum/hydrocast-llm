#!/usr/bin/env bash
set -euo pipefail
PROJECT=${HC_PROJECT_ROOT:-"$HOME/hpc/hydrocast-llm"}
cd "$PROJECT"
RUN=$(cat results/reference_history_latest.txt)
[[ -d "$RUN" ]] || exit 1
echo "TIME: $(date -Iseconds)"
echo "RUN: $RUN"
if [[ -s "$RUN/jobs.txt" ]]; then
  IDS=$(awk 'NF==2 && $2 ~ /^[0-9]+$/ {print $2}' "$RUN/jobs.txt" | sort -u | paste -sd, -)
  if [[ -n "$IDS" ]]; then
    sacct -X -j "$IDS" --format=JobID%24,JobName%20,State,Elapsed,ExitCode || true
    squeue -j "$IDS" || true
  fi
fi
for FILE in progress.json scan.json summary.json constituent_history.csv; do
  if [[ -f "$RUN/$FILE" ]]; then
    echo "========== $FILE =========="
    if [[ "$FILE" == scan.json ]]; then
      # scan.json contains the individual shard checksums; avoid flooding a watch display.
      head -24 "$RUN/$FILE"
    else
      cat "$RUN/$FILE"
    fi
  fi
done
echo '========== COVERAGE TASKS COMPLETE =========='
find "$RUN/coverage" -mindepth 2 -maxdepth 2 -name summary.json 2>/dev/null | wc -l || true
echo '========== ERRORS =========='
for FILE in "$RUN"/*.err "$RUN"/failure_*.json; do
  [[ -s "$FILE" ]] || continue
  echo "--- $FILE ---"
  tail -15 "$FILE"
done
