#!/usr/bin/env bash
# Submission only on the login node; every Python/data/model operation is batched.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
for CMD in sbatch squeue scontrol scancel; do command -v "$CMD" >/dev/null; done
test -d "$ROOT/logs"
test -x "$ROOT/.venv-hydrocast-dev-py39/bin/python"
test -f "$ROOT/results/reference_training_a1_parallel_3129345/report/summary.json"
ACTIVE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$ACTIVE" | grep -Eq '^hc_gpt2_(prep|global|regional|report)$'; then
    echo "A GPT-2 campaign is already active. Nothing submitted or cancelled."
    exit 1
fi
JOBS=(); RELEASED=0
cleanup() {
    RC=$?
    if (( RELEASED == 0 && ${#JOBS[@]} > 0 )); then
        echo "Incomplete submission chain: cancelling only ${JOBS[*]}" >&2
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
        --export="ALL,HC_STAGE=$STAGE,HC_PARENT=$PARENT" "$@" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PARENT="$HC_PARENT"
[[ "$PARENT" != self ]] || PARENT="$SLURM_JOB_ID"
[[ "$PARENT" =~ ^[0-9]+$ ]]
R="$ROOT/results/reference_gpt2_water_${PARENT}"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "GPT2_STAGE_FAILED $HC_STAGE exit=$RC run=$R; previous outputs preserved" >&2; fi' EXIT
echo "COMPUTE_STAGE: $HC_STAGE HOST: $(hostname) JOB: $SLURM_JOB_ID RUN: $R"
if [[ "$HC_STAGE" == prepare ]]; then
    mkdir -m 700 "$R"
    "$PY" -u - "$R" <<'PYTHON'
import hashlib
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import torch
import numpy
import safetensors
if not hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
    raise SystemExit('The existing neural environment requires PyTorch >=2.0; nothing installed or replaced')
print('NEURAL_ENVIRONMENT_READY', torch.__version__, numpy.__version__, safetensors.__version__, flush=True)
revision = 'c99c835be67186f937c84b17883cf4d5037accfe'
files = {
    'utp_water_model.py': '2cb75d284a2a9b20a579780242e0f2fff5f8f7b7b6a47647c026f3255d265a48',
    'utp_water_training.py': 'b6e7b72c3ae2455ba484a93de063db907e8dfc8efc77fd5fa5cdb621d439694b',
}
folder = Path(sys.argv[1])
for name, expected in files.items():
    url = 'https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/' + revision + '/src/hydrocast/' + name
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                code = response.read(1024*1024 + 1)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2: raise
            time.sleep(3)
    if len(code) > 1024*1024 or hashlib.sha256(code).hexdigest() != expected:
        raise SystemExit('Code checksum mismatch: ' + name)
    compile(code, str(folder/name), 'exec')
    with (folder/name).open('xb') as f: f.write(code)
    print('NEURAL_SOURCE_VERIFIED', name, flush=True)
(folder/'source_revision.txt').write_text(revision+'\n')
PYTHON
fi
"$PY" -u "$R/utp_water_training.py" "$HC_STAGE" \
    --run "$R" --task "${SLURM_ARRAY_TASK_ID:-0}"
BATCH
}
RAW=$(submit_stage prepare self --hold --job-name=hc_gpt2_prep \
    --cpus-per-task=4 --mem=128G --time=04:00:00 \
    --output="$ROOT/logs/hc_gpt2_prep_%j.out" --error="$ROOT/logs/hc_gpt2_prep_%j.err")
PREP=${RAW%%;*}; [[ "$PREP" =~ ^[0-9]+$ ]]; JOBS+=("$PREP")
RAW=$(submit_stage global "$PREP" --job-name=hc_gpt2_global --array=0-2%3 \
    --cpus-per-task=40 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$PREP" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_gpt2_global_%A_%a.out" --error="$ROOT/logs/hc_gpt2_global_%A_%a.err")
GLOBAL=${RAW%%;*}; [[ "$GLOBAL" =~ ^[0-9]+$ ]]; JOBS+=("$GLOBAL")
RAW=$(submit_stage regional "$PREP" --job-name=hc_gpt2_regional --array=0-29%10 \
    --cpus-per-task=40 --mem=128G --time=20-00:00:00 \
    --dependency="afterok:$GLOBAL" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_gpt2_regional_%A_%a.out" --error="$ROOT/logs/hc_gpt2_regional_%A_%a.err")
REGIONAL=${RAW%%;*}; [[ "$REGIONAL" =~ ^[0-9]+$ ]]; JOBS+=("$REGIONAL")
RAW=$(submit_stage report "$PREP" --job-name=hc_gpt2_report \
    --cpus-per-task=4 --mem=32G --time=02:00:00 \
    --dependency="afterok:$REGIONAL" --kill-on-invalid-dep=yes \
    --output="$ROOT/logs/hc_gpt2_report_%j.out" --error="$ROOT/logs/hc_gpt2_report_%j.err")
REPORT=${RAW%%;*}; [[ "$REPORT" =~ ^[0-9]+$ ]]; JOBS+=("$REPORT")
RECORD="$ROOT/results/gpt2_water_${PREP}_jobs.tsv"
(set -o noclobber; printf 'preparation\t%s\nglobal\t%s\nregional\t%s\nreport\t%s\n' \
    "$PREP" "$GLOBAL" "$REGIONAL" "$REPORT" > "$RECORD")
scontrol release "$PREP"
RELEASED=1
printf 'GPT2_WATER_CAMPAIGN_SUBMITTED\nRUN: %s\nJOBS: %s\n' \
    "$ROOT/results/reference_gpt2_water_${PREP}" "$RECORD"
cat "$RECORD"
