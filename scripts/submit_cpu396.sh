#!/usr/bin/env bash
# Login node: shell/scheduler commands only. Model/data work runs on compute nodes.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
for CMD in sbatch squeue scontrol scancel srun; do command -v "$CMD" >/dev/null; done
test -x "$ROOT/.venv-hydrocast-dev-py39/bin/python"
test -s "$ROOT/results/reference_gpt2_water_3129357/preparation_complete.json"
QUEUE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$QUEUE" | grep -Eq '^hc_cpu396_'; then
    echo "A CPU396 continuation is already queued/running; nothing resubmitted."
    exit 1
fi
JOBS=()
RELEASED=0
cleanup() {
    RC=$?
    if (( RELEASED == 0 && ${#JOBS[@]} > 0 )); then
        echo "Incomplete new submission chain; cancelling ONLY new jobs: ${JOBS[*]}" >&2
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
    sbatch --parsable --partition=longq --qos=limit --no-requeue \
      --chdir="$ROOT" --export="ALL,HC_STAGE=$STAGE,HC_PARENT=$PARENT" "$@" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute-node allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PARENT="$HC_PARENT"
[[ "$PARENT" != self ]] || PARENT="$SLURM_JOB_ID"
[[ "$PARENT" =~ ^[0-9]+$ ]]
R="$ROOT/results/reference_gpt2_cpu396_${PARENT}"
DRIVER="$ROOT/logs/hc_cpu396_${PARENT}_driver.py"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "CPU396_STAGE_FAILED: $HC_STAGE exit=$RC run=$R; saved files preserved" >&2; fi' EXIT
echo "CPU396_STAGE: $HC_STAGE HOST: $(hostname) JOB: $SLURM_JOB_ID RUN: $R"
"$PY" - "$DRIVER" "$HC_STAGE" <<'FETCH'
import hashlib
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error
path, stage = Path(sys.argv[1]), sys.argv[2]
revision = "4621c366b65c525ff3e88a88c42df4929fec07d7"
expected = "e86b2f638cfebc026e605bfb150eefcdbfc56a7d45b8e96ac458e1e428a33f81"
if stage == "snapshot":
    url = "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/" + revision + "/hpc/cpu396.py"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                source = r.read(1024 * 1024 + 1)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(3)
    if len(source) > 1024 * 1024 or hashlib.sha256(source).hexdigest() != expected:
        raise SystemExit("Runtime checksum mismatch; nothing executed")
    compile(source, str(path), "exec")
    with path.open("xb") as f:
        f.write(source)
if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise SystemExit("Runtime changed; nothing executed")
print("CPU396_RUNTIME_VERIFIED", expected, flush=True)
FETCH
if [[ "$HC_STAGE" == benchmark || "$HC_STAGE" == global ]]; then
    mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    [[ ${#HOSTS[@]} == 3 ]]
    export MASTER_ADDR="${HOSTS[0]}"
    export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
    srun --mpi=none --kill-on-bad-exit=1 --cpu-bind=cores \
      "$PY" -u "$DRIVER" "$HC_STAGE" --run "$R" --task "${SLURM_ARRAY_TASK_ID:-0}"
    if [[ "$HC_STAGE" == benchmark ]]; then
        # Only a passing numerical/throughput check reaches this controlled handoff.
        "$PY" -u "$DRIVER" switch --run "$R"
    fi
else
    "$PY" -u "$DRIVER" "$HC_STAGE" --run "$R" --task "${SLURM_ARRAY_TASK_ID:-0}"
fi
BATCH
}
RAW=$(submit_stage snapshot self --hold --job-name=hc_cpu396_copy \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=16G --time=04:00:00 \
    --output="$ROOT/logs/hc_cpu396_copy_%j.out" --error="$ROOT/logs/hc_cpu396_copy_%j.err")
COPY=${RAW%%;*}; [[ "$COPY" =~ ^[0-9]+$ ]]; JOBS+=("$COPY")
RAW=$(submit_stage benchmark "$COPY" --job-name=hc_cpu396_bench \
    --nodes=3 --ntasks=3 --ntasks-per-node=1 --cpus-per-task=44 --mem=128G --time=02:00:00 \
    --dependency="afterok:$COPY" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu396_bench_%j.out" --error="$ROOT/logs/hc_cpu396_bench_%j.err")
BENCH=${RAW%%;*}; [[ "$BENCH" =~ ^[0-9]+$ ]]; JOBS+=("$BENCH")
RAW=$(submit_stage global "$COPY" --job-name=hc_cpu396_global --array=0-2%3 \
    --nodes=3 --ntasks=3 --ntasks-per-node=1 --cpus-per-task=44 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$BENCH" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu396_global_%A_%a.out" --error="$ROOT/logs/hc_cpu396_global_%A_%a.err")
GLOBAL=${RAW%%;*}; [[ "$GLOBAL" =~ ^[0-9]+$ ]]; JOBS+=("$GLOBAL")
RAW=$(submit_stage regional "$COPY" --job-name=hc_cpu396_regional --array=0-29%10 \
    --nodes=1 --ntasks=1 --cpus-per-task=40 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$GLOBAL" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu396_regional_%A_%a.out" --error="$ROOT/logs/hc_cpu396_regional_%A_%a.err")
REGIONAL=${RAW%%;*}; [[ "$REGIONAL" =~ ^[0-9]+$ ]]; JOBS+=("$REGIONAL")
RAW=$(submit_stage report "$COPY" --job-name=hc_cpu396_report \
    --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --time=02:00:00 \
    --dependency="afterok:$REGIONAL" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu396_report_%j.out" --error="$ROOT/logs/hc_cpu396_report_%j.err")
REPORT=${RAW%%;*}; [[ "$REPORT" =~ ^[0-9]+$ ]]; JOBS+=("$REPORT")
RECORD="$ROOT/results/cpu396_${COPY}_jobs.tsv"
(set -o noclobber; printf 'snapshot\t%s\nbenchmark\t%s\nglobal\t%s\nregional\t%s\nreport\t%s\n' \
    "$COPY" "$BENCH" "$GLOBAL" "$REGIONAL" "$REPORT" > "$RECORD")
scontrol release "$COPY"
RELEASED=1
echo "CPU396_CONTINUATION_SUBMITTED"
echo "RUN: $ROOT/results/reference_gpt2_cpu396_${COPY}"
echo "JOBS: $RECORD"
echo "Old jobs continue until verified checkpoints and a measured speedup permit handoff."
cat "$RECORD"
