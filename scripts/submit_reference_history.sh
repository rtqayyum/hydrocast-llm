#!/usr/bin/env bash
# New run by default; HC_RESUME_RUN resumes only an explicitly named run.
set -euo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
PROJECT=${HC_PROJECT_ROOT:-"$HOME/hpc/hydrocast-llm"}
PROJECT=$(cd "$PROJECT" && pwd -P)
cd "$PROJECT"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
command -v sbatch >/dev/null
command -v flock >/dev/null
PY=${HC_PYTHON:-"$PROJECT/.venv-ml-cpu-py39/bin/python"}
[[ -x "$PY" ]] || { echo "Missing Python: $PY. Set HC_PYTHON to an existing pandas/NumPy environment."; exit 1; }
"$PY" -c 'import sys,numpy,pandas; assert sys.version_info >= (3,9); print(sys.version); print("NumPy",numpy.__version__,"pandas",pandas.__version__)'
CONCURRENT=${HC_HISTORY_CONCURRENCY:-32}
[[ "$CONCURRENT" =~ ^[0-9]+$ ]] && ((CONCURRENT >= 1 && CONCURRENT <= 100)) || exit 2
mkdir -p "$PROJECT/results"
exec 9>"$PROJECT/results/reference_history_submission.lock"
flock -n 9 || { echo 'Another submission command is active'; exit 1; }
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -qE '^hc_refhist_'; then
  echo 'An existing full-history pipeline is active. Nothing submitted.'
  exit 0
fi
if [[ -n "${HC_RESUME_RUN:-}" ]]; then
  RUN=$(cd "$HC_RESUME_RUN" && pwd -P)
  [[ "$RUN" == "$PROJECT/results/"reference_history_* ]] || exit 2
  [[ -f "$RUN/code/history.py" && -f "$RUN/software_SHA256SUMS.txt" ]] || exit 2
  sha256sum -c "$RUN/software_SHA256SUMS.txt"
else
  test -f "$PROJECT/data/raw/full/yoda_original/original/auxiliary.zip"
  RUN=$(mktemp -d "$PROJECT/results/reference_history_XXXXXX")
  mkdir "$RUN/code"
  cp "$CODE/src/hydrocast/history.py" "$RUN/code/history.py"
  cp "$CODE/configs/full_history.json" "$RUN/code/full_history.json"
  cp "$CODE/hpc/reference_history.sbatch" "$RUN/run.sbatch"
  git -C "$CODE" rev-parse HEAD > "$RUN/code_revision.txt" 2>/dev/null || printf 'unversioned-local-copy\n' > "$RUN/code_revision.txt"
  "$PY" -m py_compile "$RUN/code/history.py"
  bash -n "$RUN/run.sbatch"
  sha256sum "$RUN/code/history.py" "$RUN/code/full_history.json" "$RUN/run.sbatch" > "$RUN/software_SHA256SUMS.txt"
fi
"$PY" -c 'import sys,numpy,pandas,json; print(json.dumps({"python":sys.version,"numpy":numpy.__version__,"pandas":pandas.__version__},indent=2))' > "$RUN/submission_environment.json"
COUNT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["expected_constituents"])' "$RUN/code/full_history.json")
[[ "$COUNT" =~ ^[0-9]+$ ]] && ((COUNT > 0)) || exit 2
printf '%s\n' "$RUN" > "$PROJECT/results/reference_history_latest.txt.tmp"
mv "$PROJECT/results/reference_history_latest.txt.tmp" "$PROJECT/results/reference_history_latest.txt"
# Journal each successful submission immediately so partial submission is visible.
submit() {
  local label=$1 j
  shift
  j=$(sbatch --parsable "$@") || return 1
  j=${j%%;*}
  [[ "$j" =~ ^[0-9]+$ ]] || return 1
  printf '%s %s\n' "$label" "$j" >> "$RUN/jobs.txt"
  echo "SUBMITTED: $label $j" >&2
  printf '%s\n' "$j"
}
trap 'echo "Submission interrupted; inspect $RUN/jobs.txt before retrying." >&2' ERR
COMMON=(--partition=longq --qos=limit --nodes=1 --ntasks=1)
P=$(submit scan "${COMMON[@]}" --job-name=hc_refhist_scan --cpus-per-task=4 --mem=8G --time=04:00:00 \
  --output="$RUN/scan_%j.out" --error="$RUN/scan_%j.err" "$RUN/run.sbatch" "$RUN" scan "$PY" "$PROJECT")
Q=$(submit coverage "${COMMON[@]}" --job-name=hc_refhist_cov --cpus-per-task=1 --mem=8G --time=02:00:00 \
  --array="0-$((COUNT-1))%$CONCURRENT" --dependency="afterok:$P" --kill-on-invalid-dep=yes \
  --output="$RUN/coverage_%A_%a.out" --error="$RUN/coverage_%A_%a.err" "$RUN/run.sbatch" "$RUN" coverage "$PY" "$PROJECT")
F=$(submit merge "${COMMON[@]}" --job-name=hc_refhist_merge --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --dependency="afterok:$Q" --kill-on-invalid-dep=yes --output="$RUN/merge_%j.out" --error="$RUN/merge_%j.err" \
  "$RUN/run.sbatch" "$RUN" merge "$PY" "$PROJECT")
trap - ERR
echo "FULL_HISTORY_PIPELINE_SUBMITTED"
echo "RUN: $RUN"
echo "Full original CSV; no date cutoff or sampling; at most $CONCURRENT concurrent coverage CPUs."
echo "Metadata only: no measurements fitted, no models or test scores produced."
squeue -j "$P,$Q,$F" || true
