#!/usr/bin/env bash
# Submit a read-only, compute-node comparison of finished models. Never retrain.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
GPU="$HOME/hpc/hydrocast-llm-gpu/runs/gpu_3129800"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
for TOOL in sbatch squeue; do command -v "$TOOL" >/dev/null; done
[[ -d "$ROOT/logs" && -d "$ROOT/results" && -x "$PY" ]]
[[ -s "$ROOT/results/neural_baselines_3152350/TEMP/LSTM/42/summary.json" ]]
[[ -s "$ROOT/results/paper_baselines_3152331/summary.json" ]]
for SEED in 42 123 2026; do
    [[ -s "$GPU/global_seed${SEED}/summary.json" ]] || {
        echo "Global GPU seed $SEED has no completion summary. Nothing submitted." >&2
        exit 1
    }
done
QUEUE=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$QUEUE" | grep -qx hc_s2_4metrics; then
    echo 'An S2 four-metric report is already active. Nothing submitted.'
    exit 0
fi
RAW=$(sbatch --parsable --job-name=hc_s2_4metrics \
    --partition=longq --qos=limit --nodes=1 --ntasks=1 \
    --cpus-per-task=2 --mem=16G --time=01:00:00 --no-requeue \
    --chdir="$ROOT" \
    --output="$ROOT/logs/hc_s2_4metrics_%j.out" \
    --error="$ROOT/logs/hc_s2_4metrics_%j.err" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
GPU="$HOME/hpc/hydrocast-llm-gpu/runs/gpu_3129800"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
CODE="$ROOT/results/s2_comparison_code_${SLURM_JOB_ID}"
OUT="$ROOT/results/s2_comparison_${SLURM_JOB_ID}"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "S2_REPORT_FAILED exit=$RC. Original results and GPU jobs unchanged." >&2; fi' EXIT
mkdir -m 700 "$CODE"
REV="8009cb566e977373340cb9cc2bc8a17ea4eb4f7b"
EXPECTED="90b66dc64eb7a22074d03b7e04fe5f0e680fe6bb3f455799b7cb9c7a13df0236"
FILE="$CODE/compare_completed_s2.py"
curl --retry 3 --retry-delay 2 -fsSL \
    "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/$REV/paper_neural_baselines/compare_completed_s2.py" > "$FILE"
printf '%s  %s\n' "$EXPECTED" "$FILE" | sha256sum -c -
printf '%s\n' "$REV" > "$CODE/source_revision.txt"
echo "S2_REPORT_START job=$SLURM_JOB_ID host=$SLURMD_NODENAME"
"$PY" -u "$FILE" --root "$ROOT" --gpu-run "$GPU" --out "$OUT"
echo "RESULTS: $OUT/comparison.txt"
echo "FOUR_METRIC_TABLE: $OUT/comparison.html"
echo "RAW_CSV: $OUT/comparison_by_constituent.csv"
BATCH
)
JOB=${RAW%%;*}
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected scheduler response: $RAW" >&2; exit 1; }
echo "S2_FOUR_METRICS_SUBMITTED job=$JOB"
echo "STATUS: sacct -X -j $JOB --format=JobID,State,Elapsed,ExitCode"
echo "RESULTS: cat $ROOT/results/s2_comparison_${JOB}/comparison.txt"
echo "OUTPUT: $ROOT/logs/hc_s2_4metrics_${JOB}.out"
echo "ERRORS: $ROOT/logs/hc_s2_4metrics_${JOB}.err"
echo 'No training, inference or GPU cancellation submitted.'
squeue -j 3129801,3129802,3129803 -o '%.22i %.20j %.3t %.12M %R' || true
