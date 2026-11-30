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
test -s "$ROOT/results/reference_history_latest.txt"
HISTORY=$(cat "$ROOT/results/reference_history_latest.txt")
"$PY" - "$ROOT" "$HISTORY" <<'PY'
import json, sys
from pathlib import Path
root, h = map(lambda x: Path(x).resolve(), sys.argv[1:])
if h.parent != root / 'results':
    raise SystemExit('History run must be under PROJECT/results')
d = json.loads((h / 'summary.json').read_text())
if d['status'] != 'full_history_metadata_complete':
    raise SystemExit('History scan must finish first')
if not (h / 'stations.csv').is_file():
    raise SystemExit('Missing history station catalog')
print('COMPLETED_HISTORY_SELECTED:', h)
PY
mkdir -p "$ROOT/results"
exec 9>"$ROOT/results/.reference_regions_submit.lock"
flock -n 9 || { echo 'A region submission is already in progress.'; exit 1; }
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -Fxq hc_regions; then
    echo 'Region-mapping job already active; nothing submitted.'
    exit 1
fi
R=$(mktemp -d "$ROOT/results/reference_regions_XXXXXX")
mkdir "$R/code"
cp "$CODE/src/hydrocast/geography.py" "$R/code/geography.py"
cp "$CODE/hpc/reference_regions.sbatch" "$R/code/run.sbatch"
printf '%s\n' "$HISTORY" > "$R/history_run.txt"
"$PY" -m py_compile "$R/code/geography.py"
bash -n "$R/code/run.sbatch"
sha256sum "$R/code/geography.py" "$R/code/run.sbatch" "$R/history_run.txt" > "$R/software_SHA256SUMS.txt"
printf '%s\n' "$CODE" > "$R/source_checkout.txt"
if git -C "$CODE" rev-parse HEAD > "$R/source_revision.txt" 2>/dev/null; then :; else
    echo 'unavailable; code content hashes recorded' > "$R/source_revision.txt"
fi
J=$(sbatch --parsable --job-name=hc_regions --partition=longq --qos=limit \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G --time=02:00:00 \
    --output="$R/regions_%j.out" --error="$R/regions_%j.err" \
    "$R/code/run.sbatch" "$ROOT" "$R" "$PY")
J=${J%%;*}
[[ "$J" =~ ^[0-9]+$ ]] || { echo 'Unexpected sbatch output; inspect run before resubmitting.'; exit 1; }
printf '%s\n' "$J" > "$R/job.txt"
printf '%s\n' "$R" > "$ROOT/results/reference_regions_latest.txt.tmp"
mv "$ROOT/results/reference_regions_latest.txt.tmp" "$ROOT/results/reference_regions_latest.txt"
echo "REGIONAL_MAPPING_SUBMITTED: $J"
echo "RUN: $R"
echo 'Reuses completed history; no observation rescan, downloads, training, or test scoring.'
squeue -j "$J" || true
