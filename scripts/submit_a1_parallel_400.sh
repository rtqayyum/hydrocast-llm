#!/usr/bin/env bash
# Scheduler orchestration only; Python/data processing run inside allocations.
set -euo pipefail
ROOT="${HC_PROJECT_ROOT:-$HOME/hpc/hydrocast-llm}"
cd "$ROOT"
ROOT="$PWD"
test -d "$ROOT/logs"
test -d "$ROOT/results"
test -x "$ROOT/.venv-ml-cpu-py39/bin/python"
for CMD in sbatch squeue scontrol scancel; do command -v "$CMD" >/dev/null; done
QUEUE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$QUEUE" | grep -Eq '^(hc_train_a1|hc_a1p_prep|hc_a1p_fit|hc_a1p_report)$'; then
    echo "An A1 training campaign is already active. Nothing submitted or cancelled."
    exit 1
fi
JOBS=()
RELEASED=0
cleanup() {
    RC=$?
    if (( RELEASED == 0 && ${#JOBS[@]} > 0 )); then
        echo "Submission chain incomplete; cancelling only jobs created by this invocation: ${JOBS[*]}" >&2
        scancel "${JOBS[@]}" || true
    fi
    return "$RC"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

submit_stage() {
    local STAGE="$1" PARENT="$2"
    shift 2
    sbatch --parsable --partition=longq --qos=limit \
        --nodes=1 --ntasks=1 --no-requeue --chdir="$ROOT" \
        --export="ALL,HC_PROJECT_ROOT=$ROOT,HC_A1P_STAGE=$STAGE,HC_A1P_PARENT=$PARENT" \
        "$@" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
cd "$HC_PROJECT_ROOT"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$HC_PROJECT_ROOT/.venv-ml-cpu-py39/bin/python" -u - <<'PY'
import hashlib, os, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
revision = "539b2a5dff2eebb04769fab4b46edd60d484f613"
expected = "49e9b626aa21e523e179fba9ac228ee15ddc96027a2c7af3c0ea148144f5ef09"
url = ("https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/" + revision
       + "/hpc/a1_parallel_stage.py")
for attempt in range(3):
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            source = response.read(1024 * 1024 + 1)
        break
    except (urllib.error.URLError, TimeoutError):
        if attempt == 2: raise
        time.sleep(2)
if len(source) > 1024 * 1024 or hashlib.sha256(source).hexdigest() != expected:
    raise SystemExit("Parallel runner checksum mismatch; not executed")
path = Path(os.environ["HC_PROJECT_ROOT"]) / "logs" / (
    "hc_a1p_" + os.environ["SLURM_JOB_ID"] + "_"
    + os.environ.get("SLURM_ARRAY_TASK_ID", "single") + "_runner.py")
compile(source, str(path), "exec")
with path.open("xb") as stream: stream.write(source)
print("PARALLEL_RUNNER_VERIFIED", flush=True)
os.execv(sys.executable, [sys.executable, "-u", str(path),
         os.environ["HC_A1P_STAGE"], os.environ["HC_A1P_PARENT"]])
PY
BATCH
}

RAW=$(submit_stage prepare self --hold --job-name=hc_a1p_prep \
    --cpus-per-task=4 --mem=128G --time=04:00:00 \
    --output="$ROOT/logs/hc_a1p_prep_%j.out" --error="$ROOT/logs/hc_a1p_prep_%j.err")
PREP=${RAW%%;*}
[[ "$PREP" =~ ^[0-9]+$ ]] || { echo "Invalid preparation ID: $RAW" >&2; exit 1; }
JOBS+=("$PREP")
echo "SUBMITTED preparation $PREP (held until the dependency chain is ready)"

RAW=$(submit_stage fit "$PREP" --job-name=hc_a1p_fit \
    --array=0-9%10 --cpus-per-task=40 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$PREP" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_a1p_fit_%A_%a.out" --error="$ROOT/logs/hc_a1p_fit_%A_%a.err")
FIT=${RAW%%;*}
[[ "$FIT" =~ ^[0-9]+$ ]] || { echo "Invalid training ID: $RAW" >&2; exit 1; }
JOBS+=("$FIT")
echo "SUBMITTED training_array $FIT"

RAW=$(submit_stage report "$PREP" --job-name=hc_a1p_report \
    --cpus-per-task=2 --mem=16G --time=01:00:00 \
    --dependency="afterok:$FIT" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_a1p_report_%j.out" --error="$ROOT/logs/hc_a1p_report_%j.err")
REPORT=${RAW%%;*}
[[ "$REPORT" =~ ^[0-9]+$ ]] || { echo "Invalid report ID: $RAW" >&2; exit 1; }
JOBS+=("$REPORT")
RECORD="$ROOT/results/a1_parallel_${PREP}_jobs.tsv"
( set -o noclobber; printf 'preparation\t%s\ntraining_array\t%s\nreport\t%s\n' \
    "$PREP" "$FIT" "$REPORT" > "$RECORD" )
scontrol release "$PREP"
RELEASED=1
printf '\n400-CPU TRAINING CAMPAIGN SUBMITTED\nPREP=%s\nARRAY=%s\nREPORT=%s\n' "$PREP" "$FIT" "$REPORT"
echo "RUN: $ROOT/results/reference_training_a1_parallel_${PREP}"
echo "JOB RECORD: $RECORD"
echo "Training request: up to 10 concurrent tasks x 40 CPUs; 128 GiB per task."
echo "20 days is the per-task limit, not an expected runtime. Slurm decides admission and start times."
