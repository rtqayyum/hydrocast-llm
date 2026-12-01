#!/usr/bin/env bash
# Shell/scheduler work only here; all Python, copies, installs and training are compute jobs.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
GPU_ROOT="$HOME/hpc/hydrocast-llm-gpu"
CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for CMD in sbatch squeue scontrol scancel; do command -v "$CMD" >/dev/null; done
test -x "$ROOT/.venv-hydrocast-dev-py39/bin/python"
test -f "$CODE/gpu1.py"
mkdir -p "$GPU_ROOT/logs" "$GPU_ROOT/runs"
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -Eq '^hc_gpu1_(copy|global|region|report)$'; then
    echo 'A separate GPU campaign is already active; no duplicate submitted.'
    exit 1
fi
GPU_CPUS=${HC_GPU_CPUS:-64}
[[ "$GPU_CPUS" =~ ^[1-9][0-9]*$ ]]
# Honor the advertised gpuq partition maximum without assuming longq limits apply.
PINFO=$(scontrol show partition gpuq -o)
PTIME=$(printf '%s\n' "$PINFO" | sed -n 's/.* MaxTime=\([^ ]*\).*/\1/p')
[[ -n "$PTIME" ]] || { echo 'Could not determine gpuq time limit' >&2; exit 1; }
GPU_TIME=${HC_GPU_TIME:-$PTIME}
if [[ "$GPU_TIME" == UNLIMITED || "$GPU_TIME" == INFINITE ]]; then GPU_TIME=20-00:00:00; fi
# Cap unlimited or very long partition limits at 20 days. Explicit overrides are passed to Slurm.
if [[ -z "${HC_GPU_TIME:-}" && "$GPU_TIME" =~ ^([0-9]+)- ]]; then
    if (( ${BASH_REMATCH[1]} > 20 )); then GPU_TIME=20-00:00:00; fi
fi
JOBS=(); RELEASED=0
cleanup() {
    local RC=$?
    if (( RELEASED == 0 && ${#JOBS[@]} > 0 )); then
        echo "Rolling back ONLY newly created GPU-chain jobs: ${JOBS[*]}" >&2
        scancel "${JOBS[@]}" || true
    fi
    return "$RC"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
submit_stage() {
    local STAGE="$1" RUN="$2"
    shift 2
    sbatch --parsable --nodes=1 --ntasks=1 --no-requeue \
        --chdir="$GPU_ROOT" \
        --export="ALL,HC_GPU_STAGE=$STAGE,HC_GPU_RUN=$RUN,HC_GPU_CODE=$CODE" \
        "$@" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Use sbatch}"
: "${SLURMD_NODENAME:?No compute-node allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
GPU_ROOT="$HOME/hpc/hydrocast-llm-gpu"
R="$HC_GPU_RUN"
[[ "$R" != self ]] || R="$GPU_ROOT/runs/gpu_${SLURM_JOB_ID}"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$HC_GPU_STAGE" == snapshot ]]; then
    mkdir -m 700 "$R"
    cp -- "$HC_GPU_CODE/gpu1.py" "$R/gpu1.py"
    cp -- "$HC_GPU_CODE/submit_gpu1.sh" "$R/submission_source.sh"
    cp -- "$0" "$R/preparation_job.sbatch"
    CPU_PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
    "$CPU_PY" -u "$R/gpu1.py" snapshot --root "$ROOT" --run "$R"
    echo 'GPU_ENVIRONMENT_SETUP_START (isolated environment; CPU environments unchanged)'
    "$CPU_PY" -m venv "$R/environment"
    PY="$R/environment/bin/python"
    "$PY" -m pip install --only-binary=:all: --no-cache-dir \
        numpy==1.26.4 safetensors==0.7.0
    "$PY" -m pip install --only-binary=:all: --no-cache-dir \
        torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
    "$PY" -m pip check
    "$PY" -m pip freeze > "$R/environment_frozen.txt"
    "$PY" - "$R" <<'PY'
import json
from pathlib import Path
import sys
import torch, numpy, safetensors
r=Path(sys.argv[1])
if torch.__version__.split('+')[0] != '2.5.1' or torch.version.cuda != '11.8':
    raise SystemExit('Unexpected GPU build; CPU environment untouched')
(r/'environment_ready.json').write_text(json.dumps({
    'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
    'numpy':numpy.__version__,'safetensors':safetensors.__version__,
    'gpu_hardware_test_pending':True,'cpu_environment_modified':False},indent=2)+'\n')
print('GPU_ENVIRONMENT_READY',torch.__version__,flush=True)
PY
    echo "GPU_PREPARATION_COMPLETE: $R"
else
    test -f "$R/environment_ready.json"
    if [[ "$HC_GPU_STAGE" == global || "$HC_GPU_STAGE" == regional ]]; then
        nvidia-smi || true
    fi
    exec "$R/environment/bin/python" -u "$R/gpu1.py" "$HC_GPU_STAGE" \
        --run "$R" --task "${SLURM_ARRAY_TASK_ID:-0}"
fi
BATCH
}
# Optional resume uses the same GPU workspace and existing GPU checkpoints.
if [[ $# == 2 && "$1" == --resume ]]; then
    RUN=$(cd -- "$2" && pwd)
    [[ "$RUN" == "$GPU_ROOT"/runs/gpu_* ]]
    test -f "$RUN/environment_ready.json"
    DEP=()
    RECORD_TAG="resume_$(date +%Y%m%d_%H%M%S)_$$"
    COPY=existing
elif [[ $# == 0 ]]; then
    RAW=$(submit_stage snapshot self --hold --partition=longq --qos=limit \
        --job-name=hc_gpu1_copy --cpus-per-task=4 --mem=32G --time=04:00:00 \
        --output="$GPU_ROOT/logs/copy_%j.out" --error="$GPU_ROOT/logs/copy_%j.err")
    COPY=${RAW%%;*}; [[ "$COPY" =~ ^[0-9]+$ ]]; JOBS+=("$COPY")
    RUN="$GPU_ROOT/runs/gpu_${COPY}"
    RECORD_TAG="$COPY"
    DEP=("--dependency=afterok:$COPY" --kill-on-invalid-dep=yes)
else
    echo 'Usage: bash submit_gpu1.sh [--resume /absolute/GPU/run]' >&2; exit 2
fi
# Array concurrency one, plus stage barriers: this campaign never allocates >1 GPU at once.
RAW=$(submit_stage global "$RUN" --partition=gpuq --job-name=hc_gpu1_global \
    --array=0-2%1 --gres=gpu:1 --cpus-per-task="$GPU_CPUS" --mem=128G --time="$GPU_TIME" \
    --signal=B:USR1@180 "${DEP[@]}" \
    --output="$GPU_ROOT/logs/global_%A_%a.out" --error="$GPU_ROOT/logs/global_%A_%a.err")
GLOBAL=${RAW%%;*}; [[ "$GLOBAL" =~ ^[0-9]+$ ]]; JOBS+=("$GLOBAL")
RAW=$(submit_stage regional "$RUN" --partition=gpuq --job-name=hc_gpu1_region \
    --array=0-29%1 --gres=gpu:1 --cpus-per-task="$GPU_CPUS" --mem=128G --time="$GPU_TIME" \
    --signal=B:USR1@180 --dependency="afterok:$GLOBAL" --kill-on-invalid-dep=yes \
    --output="$GPU_ROOT/logs/regional_%A_%a.out" --error="$GPU_ROOT/logs/regional_%A_%a.err")
REGIONAL=${RAW%%;*}; [[ "$REGIONAL" =~ ^[0-9]+$ ]]; JOBS+=("$REGIONAL")
RAW=$(submit_stage report "$RUN" --partition=longq --qos=limit --job-name=hc_gpu1_report \
    --cpus-per-task=4 --mem=32G --time=02:00:00 \
    --dependency="afterok:$REGIONAL" --kill-on-invalid-dep=yes \
    --output="$GPU_ROOT/logs/report_%j.out" --error="$GPU_ROOT/logs/report_%j.err")
REPORT=${RAW%%;*}; [[ "$REPORT" =~ ^[0-9]+$ ]]; JOBS+=("$REPORT")
RECORD="$GPU_ROOT/campaign_${RECORD_TAG}_jobs.tsv"
(set -o noclobber; printf 'run\t%s\npreparation\t%s\nglobal\t%s\nregional\t%s\nreport\t%s\n' \
    "$RUN" "$COPY" "$GLOBAL" "$REGIONAL" "$REPORT" > "$RECORD")
if [[ "$COPY" != existing ]]; then scontrol release "$COPY"; fi
RELEASED=1
echo "GPU_PARALLEL_CAMPAIGN_SUBMITTED: $RUN"
echo "GPU request: 1 GPU, $GPU_CPUS CPUs, 128G RAM, time ceiling $GPU_TIME per task"
echo 'CPU training jobs were NOT cancelled, suspended, or modified.'
cat "$RECORD"
