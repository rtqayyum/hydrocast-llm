#!/usr/bin/env bash
# HydroCast report-only repair: reconcile verified legacy A1 split metadata.
# Login node: shell/download/sbatch only. Python and tables execute on compute.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
REPO_REV="e5efa447553efca3e5aed1c0127a3b051ccf6a53"
SOURCE_SHA256="281e6202c34bd23505b9841381c2e77591c140d7fb8d40309b360d969d54088c"
TRAINER_REV="2f0ce3bf9f6dc7f746f9e7026f55b04b2e23bd81"
TRAINER_SHA256="cba2e0926c03cb28893b6284deaadb1494c622adb0038c7082950e0b5cacb592"
NEURAL_RUN="$ROOT/results/neural_baselines_3152350"
CLASSICAL="$ROOT/results/paper_baselines_3152331/paper_table_validation_overall.csv"
TRAINER="$ROOT/paper_neural_baselines/versions/$TRAINER_REV/neural_baselines.py"
SOURCE_DIR="$ROOT/paper_neural_baselines/report_repair/$REPO_REV"
SOURCE="$SOURCE_DIR/paper_tables_v2.py"
for cmd in module sbatch squeue curl sha256sum awk mktemp; do
  if ! command -v "$cmd" >/dev/null; then echo "Missing command: $cmd" >&2; exit 1; fi
done
[[ -x "$PY" && -s "$CLASSICAL" && -s "$TRAINER" && -d "$NEURAL_RUN" ]] || {
  echo 'Missing an original A1 input, frozen trainer source or neural run. No jobs submitted.' >&2; exit 1;
}
[[ "$(sha256sum "$TRAINER" | awk '{print $1}')" == "$TRAINER_SHA256" ]] || {
  echo 'Original neural code changed; no jobs submitted.' >&2; exit 1;
}
if squeue -h -u "$USER" -o '%j' | grep -q '^hc_paper_fix$'; then
  echo 'Report-repair job already queued/running; refusing duplicate.' >&2; exit 1
fi
mkdir -p -m 700 "$SOURCE_DIR"
if [[ ! -e "$SOURCE" ]]; then
  TMP="$(mktemp "$SOURCE_DIR/.tmp.XXXXXXXX")"
  trap 'rm -f "$TMP"' EXIT
  curl --retry 3 -fsSL "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/$REPO_REV/paper_neural_baselines/paper_tables_v2.py" > "$TMP"
  [[ "$(sha256sum "$TMP" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
    echo 'Downloaded report source checksum mismatch; no jobs submitted.' >&2; exit 1;
  }
  chmod 600 "$TMP"
  mv -n "$TMP" "$SOURCE"
fi
[[ "$(sha256sum "$SOURCE" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
  echo 'Cached report source checksum mismatch; no jobs submitted.' >&2; exit 1;
}

ID_RAW="$(sbatch --parsable --partition=longq --qos=limit --no-requeue \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
  --array=0-1%2 --job-name=hc_paper_fix --chdir="$ROOT" \
  --export="ALL,HC_FIX_SOURCE=$SOURCE,HC_FIX_TRAINER=$TRAINER,HC_FIX_RUN=$NEURAL_RUN,HC_FIX_CLASSICAL=$CLASSICAL,HC_FIX_ROOT=$ROOT" \
  --output="$ROOT/logs/hc_paper_fix_%A_%a.out" \
  --error="$ROOT/logs/hc_paper_fix_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "${SLURM_ARRAY_JOB_ID:-}" =~ ^[0-9]+$ ]]
[[ -n "${SLURMD_NODENAME:-}" && "$SLURMD_NODENAME" != login* && "$SLURMD_NODENAME" != logon* ]]
[[ "$(sha256sum "$HC_FIX_SOURCE" | awk '{print $1}')" == '281e6202c34bd23505b9841381c2e77591c140d7fb8d40309b360d969d54088c' ]]
[[ "$(sha256sum "$HC_FIX_TRAINER" | awk '{print $1}')" == 'cba2e0926c03cb28893b6284deaadb1494c622adb0038c7082950e0b5cacb592' ]]
ROOT="$HC_FIX_ROOT"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
unset PYTHONHOME PYTHONPATH OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH="$(dirname "$HC_FIX_TRAINER")"
REPORT_PARENT="$ROOT/results/paper_table_recovery_3152350_${SLURM_ARRAY_JOB_ID}"
mkdir -p -m 700 "$REPORT_PARENT"
DATASET="$ROOT/results/reference_gpt2_water_3129357/dataset.json"
FEATURES="$($PY - "$DATASET" <<'PY'
import json,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
p=Path(r['baseline'])/'features'
if not (p/'summary.json').is_file():raise SystemExit('Missing original A1 baseline features')
print(p)
PY
)"
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
  echo 'PAPER_FIX_START classical_only'
  "$PY" -u "$HC_FIX_SOURCE" --classical "$HC_FIX_CLASSICAL" --out "$REPORT_PARENT/classical"
  test -s "$REPORT_PARENT/classical/report_manifest.json"
  echo "PAPER_FIX_COMPLETE classical_only $REPORT_PARENT/classical"
elif [[ "$SLURM_ARRAY_TASK_ID" == 1 ]]; then
  echo 'PAPER_FIX_START classical_plus_180_neural_fits'
  "$PY" -u "$HC_FIX_SOURCE" --classical "$HC_FIX_CLASSICAL" \
    --neural-run "$HC_FIX_RUN" --features "$FEATURES" --out "$REPORT_PARENT/combined"
  test -s "$REPORT_PARENT/combined/report_manifest.json"
  echo "PAPER_FIX_COMPLETE combined $REPORT_PARENT/combined"
else
  echo 'Unexpected task number' >&2; exit 1
fi
SBATCH
)"
ID="${ID_RAW%%;*}"
[[ "$ID" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm job ID: $ID_RAW" >&2; exit 1; }
echo "PAPER_TABLE_RECOVERY_SUBMITTED job=$ID classical_task=0 combined_task=1"
echo "OUTPUT=$ROOT/results/paper_table_recovery_3152350_${ID}/"
echo "LOGS=$ROOT/logs/hc_paper_fix_${ID}_{0,1}.{out,err}"
echo "STATUS=sacct -X -j $ID --format=JobID,State,Elapsed,ExitCode"
echo "GPU_STATUS (scheduler; no changes):"
squeue -j 3129801,3129802,3129803 -o '%.22i %.20j %.3t %.12M %R' || true
echo 'GPU_PROGRESS (last recorded):'
if [[ -f "$ROOT/scripts/monitor_cpu_gpu_combined.sh" ]]; then
  bash "$ROOT/scripts/monitor_cpu_gpu_combined.sh" \
    | sed -n '/========== GPU:/,/========== ACTIVE \/ PENDING JOBS ==========/p' \
    | sed '$d' || true
fi