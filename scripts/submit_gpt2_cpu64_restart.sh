#!/usr/bin/env bash
# Submit once. No manual scancel: the compute handoff verifies snapshots first.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
test -x "$ROOT/.venv-hydrocast-dev-py39/bin/python"
test -s "$ROOT/results/reference_gpt2_water_3129357/preparation_complete.json"
for CMD in sbatch squeue scontrol scancel; do command -v "$CMD" >/dev/null; done
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -Eq '^hc_cpu64_(handoff|global|regional|report)$'; then
    echo "A CPU64 handoff or training campaign is already active. Nothing submitted."
    exit 1
fi
DONE=$(find "$ROOT/results" -maxdepth 2 -type f -path '*/reference_gpt2_cpu64_*/cpu_restart_ready.json' -print -quit)
if [[ -n "$DONE" ]]; then
    echo "A verified CPU64 handoff already exists: $DONE"
    echo "Do not restart from the older campaign; use the existing CPU64 run."
    exit 1
fi
JOBS=(); RELEASED=0
cleanup() {
    RC=$?
    if (( RELEASED == 0 && ${#JOBS[@]} > 0 )); then
        echo "Incomplete submission; cancelling only NEW jobs: ${JOBS[*]}" >&2
        scancel "${JOBS[@]}" || true
    fi
    return "$RC"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
submit_stage() {
    local STAGE="$1" PARENT="$2"; shift 2
    sbatch --parsable --partition=longq --qos=limit \
        --nodes=1 --ntasks=1 --no-requeue --chdir="$ROOT" \
        --export="ALL,HC_CPU64_STAGE=$STAGE,HC_CPU64_PARENT=$PARENT" \
        "$@" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PARENT="$HC_CPU64_PARENT"
[[ "$PARENT" != self ]] || PARENT="$SLURM_JOB_ID"
[[ "$PARENT" =~ ^[0-9]+$ ]]
R="$ROOT/results/reference_gpt2_cpu64_${PARENT}"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$ROOT/.venv-hydrocast-dev-py39/bin/python" -u - "$ROOT" "$R" <<'PY'
import hashlib, os, sys, time, urllib.request, urllib.error
from pathlib import Path
root, run = map(Path, sys.argv[1:])
rev = "fa3441f2366d8d758a302c664e05f7d0b5c05343"
expected = "0007198801ca8fc8a97297535945a2a81394fe7a5943ac25b6e54612a7f5cd25"
url = "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/" + rev + "/hpc/resume_gpt2_cpu64.py"
for attempt in range(3):
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read(1024 * 1024 + 1)
        break
    except (urllib.error.URLError, TimeoutError):
        if attempt == 2: raise
        time.sleep(3)
if len(body) > 1024 * 1024 or hashlib.sha256(body).hexdigest() != expected:
    raise SystemExit("Restart source verification failed; no restart code executed")
p = root / "logs" / ("hc_cpu64_" + os.environ["SLURM_JOB_ID"] + "_" + os.environ.get("SLURM_ARRAY_TASK_ID", "single") + "_runner.py")
compile(body, str(p), "exec")
with p.open("xb") as stream: stream.write(body)
print("CPU64_RUNNER_VERIFIED", expected, flush=True)
os.execv(sys.executable, [sys.executable, "-u", str(p), os.environ["HC_CPU64_STAGE"],
    "--root", str(root), "--run", str(run), "--task", os.environ.get("SLURM_ARRAY_TASK_ID", "0")])
PY
BATCH
}
RAW=$(submit_stage handoff self --hold --job-name=hc_cpu64_handoff \
    --cpus-per-task=2 --mem=8G --time=04:00:00 \
    --output="$ROOT/logs/hc_cpu64_handoff_%j.out" --error="$ROOT/logs/hc_cpu64_handoff_%j.err")
PREP=${RAW%%;*}; [[ "$PREP" =~ ^[0-9]+$ ]]; JOBS+=("$PREP")
RAW=$(submit_stage global "$PREP" --job-name=hc_cpu64_global \
    --array=0-2%3 --cpus-per-task=64 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$PREP" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu64_global_%A_%a.out" --error="$ROOT/logs/hc_cpu64_global_%A_%a.err")
GLOBAL=${RAW%%;*}; [[ "$GLOBAL" =~ ^[0-9]+$ ]]; JOBS+=("$GLOBAL")
RAW=$(submit_stage regional "$PREP" --job-name=hc_cpu64_regional \
    --array=0-29%6 --cpus-per-task=64 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$GLOBAL" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu64_regional_%A_%a.out" --error="$ROOT/logs/hc_cpu64_regional_%A_%a.err")
REGIONAL=${RAW%%;*}; [[ "$REGIONAL" =~ ^[0-9]+$ ]]; JOBS+=("$REGIONAL")
RAW=$(submit_stage report "$PREP" --job-name=hc_cpu64_report \
    --cpus-per-task=4 --mem=32G --time=02:00:00 \
    --dependency="afterok:$REGIONAL" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_cpu64_report_%j.out" --error="$ROOT/logs/hc_cpu64_report_%j.err")
REPORT=${RAW%%;*}; [[ "$REPORT" =~ ^[0-9]+$ ]]; JOBS+=("$REPORT")
RECORD="$ROOT/results/gpt2_cpu64_${PREP}_jobs.tsv"
(set -o noclobber; printf 'handoff\t%s\nglobal\t%s\nregional\t%s\nreport\t%s\n' \
    "$PREP" "$GLOBAL" "$REGIONAL" "$REPORT" > "$RECORD")
scontrol release "$PREP"
RELEASED=1
echo "CHECKPOINT_SAFE_CPU64_RESTART_SUBMITTED"
echo "RUN: $ROOT/results/reference_gpt2_cpu64_${PREP}"
echo "JOBS: $RECORD"
cat "$RECORD"
echo "Old jobs are stopped by the compute handoff only AFTER verified checkpoint copies exist."
