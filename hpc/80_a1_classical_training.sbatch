#!/usr/bin/env bash
#SBATCH --job-name=hc_train_a1
#SBATCH --partition=longq
#SBATCH --qos=limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --dependency=singleton
#SBATCH --no-requeue
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PY="$ROOT/.venv-ml-cpu-py39/bin/python"
R="$ROOT/results/reference_training_a1_${SLURM_JOB_ID}"
CONTRACT="$ROOT/results/reference_contract_a1_${SLURM_JOB_ID}"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "TRAINING_CAMPAIGN_FAILED: exit=$RC RUN=$R; outputs preserved" >&2; fi' EXIT
echo "COMPUTE_HOST: $(hostname) JOB: $SLURM_JOB_ID"
echo "RUN: $R"
test -x "$PY"
mkdir -m 700 "$R"
mkdir "$R/code"
cp -- "$0" "$R/submitted_job.sbatch"
"$PY" - "$R/code" <<'PYTHON'
import hashlib
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
folder = Path(sys.argv[1])
revision = "e95cf9646c51030d5fc707d91cca43e17ccf0439"
files = {
    "represented_contract.py": "9361d9b1002d66cd95546b3b07aad3328c35e1b6ad154f58459c4fbd18fb7fbd",
    "train_baselines.py": "7ea3da16e0fbf88e79da745c73c8505bfa8d9a4aa4b54552560f4b96e7158949",
}
for name, wanted in files.items():
    url = "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/" + revision + "/src/hydrocast/" + name
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                source = response.read(1024 * 1024 + 1)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2)
    if len(source) > 1024 * 1024 or hashlib.sha256(source).hexdigest() != wanted:
        raise SystemExit("Source checksum mismatch: " + name)
    compile(source, str(folder / name), "exec")
    with (folder / name).open("xb") as f:
        f.write(source)
    print("CODE_VERIFIED", name, flush=True)
(folder / "source_revision.txt").write_text(revision + "\n")
PYTHON
"$PY" -u "$R/code/train_baselines.py" preflight
sha256sum "$R/code/represented_contract.py" "$R/code/train_baselines.py" > "$R/software_SHA256SUMS.txt"
echo "========== FIXED TRAINING DATASET =========="
"$PY" -u "$R/code/represented_contract.py" \
    --root "$ROOT" \
    --panel "$ROOT/results/reference_panel_index_3129326" \
    --previous "$ROOT/results/reference_development_contract_3129343" \
    --diagnostic "$ROOT/results/reference_contract_diagnostics_3129344" \
    --out "$CONTRACT" \
    --acknowledge-amendment A1_MAINBASIN_FIXED_CALENDAR
printf '%s\n' "$CONTRACT" > "$R/contract_path.txt"
"$PY" -u "$R/code/train_baselines.py" prepare --contract "$CONTRACT" --out "$R/features"
echo "========== ACTUAL MODEL TRAINING =========="
CORES=(TEMP EC pH DO NO3N NO2N TP TRP TSS TN)
CPUS=${SLURM_CPUS_PER_TASK:?}
(( CPUS >= 2 ))
WORKERS=$(( CPUS / 2 ))
(( WORKERS <= 8 )) || WORKERS=8
PIDS=()
wait_wave() {
    local PID FAILED=0
    for PID in "${PIDS[@]}"; do
        if ! wait "$PID"; then FAILED=1; fi
    done
    PIDS=()
    return "$FAILED"
}
for C in "${CORES[@]}"; do
    (
        if "$PY" -u "$R/code/train_baselines.py" fit \
            --data "$R/features" --out "$R/models/$C" \
            --constituent "$C" --workers "$WORKERS" \
            > "$R/train_${C}.out" 2> "$R/train_${C}.err"
        then
            echo "CONSTITUENT_FINISHED $C"
        else
            echo "CONSTITUENT_FAILED $C" >&2
            tail -30 "$R/train_${C}.err" >&2
            exit 1
        fi
    ) &
    PIDS+=("$!")
    if (( ${#PIDS[@]} == 2 )); then wait_wave; fi
done
wait_wave
sha256sum -c "$R/software_SHA256SUMS.txt"
echo "========== VALIDATION REPORT =========="
"$PY" -u "$R/code/train_baselines.py" report \
    --data "$R/features" --models "$R/models" --out "$R/report"
cat "$R/report/summary.json"
echo
cat "$R/report/validation_metrics.csv"
echo "TRAINING_CAMPAIGN_COMPLETE: $R"
