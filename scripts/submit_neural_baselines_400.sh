#!/usr/bin/env bash
# GitHub-pinned, immutable full A1 neural-baseline campaign. Login: fetch small source, submit only.
# All torch/NumPy training, validation and table rendering run on Slurm COMPUTE nodes.
set -euo pipefail
ROOT="$HOME/hpc/hydrocast-llm"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
CLASSICAL="$ROOT/results/paper_baselines_3152331/paper_table_validation_overall.csv"
DSET="$ROOT/results/reference_gpt2_water_3129357/dataset.json"
REV="2f0ce3bf9f6dc7f746f9e7026f55b04b2e23bd81"
CODE="$ROOT/paper_neural_baselines/versions/$REV"
MAX_PARALLEL="${HC_NEURAL_MAX_PARALLEL:-50}"
[[ "$MAX_PARALLEL" =~ ^[0-9]+$ ]] && (( MAX_PARALLEL >= 1 && MAX_PARALLEL <= 50 )) || {
  echo 'HC_NEURAL_MAX_PARALLEL must be from 1 to 50 (8 CPUs/task, up to 400 CPUs)' >&2; exit 1;
}
for CMD in sbatch squeue scontrol scancel curl sha256sum mktemp; do
  command -v "$CMD" >/dev/null || { echo "Missing command: $CMD" >&2; exit 1; }
done
[[ -d "$ROOT/logs" && -d "$ROOT/results" && -x "$PY" && -s "$CLASSICAL" && -s "$DSET" ]] || {
  echo 'Missing original A1 classical/LLM data or CPU PyTorch environment. No jobs submitted.' >&2; exit 1;
}
if squeue -h -u "$USER" -o '%j' | grep -Eq '^hc_neural_(preflight|fit|paper|report)$'; then
  echo 'An independent neural baseline campaign is already queued/running. Refusing duplicate submission.' >&2
  exit 1
fi
mkdir -p -m 700 "$CODE"
# Files are from a fixed commit, verified by sha256 after download.
fetch() {
  local file="$1" expected="$2" dest="$CODE/$1" temp
  if [[ -f "$dest" ]]; then
    [[ "$(sha256sum "$dest" | awk '{print $1}')" == "$expected" ]] || {
      echo "Existing pinned source changed: $dest" >&2; exit 1;
    }
    return
  fi
  temp="$(mktemp "$CODE/.download.XXXXXXXX")"
  if ! curl --retry 3 --retry-delay 2 -fsSL \
    "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/$REV/paper_neural_baselines/$file" > "$temp"; then
    rm -f "$temp"; echo "Cannot download pinned source $file" >&2; exit 1
  fi
  [[ "$(sha256sum "$temp" | awk '{print $1}')" == "$expected" ]] || {
    rm -f "$temp";echo "Source checksum mismatch: $file" >&2;exit 1;
  }
  chmod 600 "$temp"; mv -n "$temp" "$dest" || exit 1
  [[ ! -e "$temp" ]] || rm -f "$temp"
}
fetch neural_baselines.py 'cba2e0926c03cb28893b6284deaadb1494c622adb0038c7082950e0b5cacb592'
fetch paper_tables.py '621a69ecfd65b5193fe2cd3c84ba0ad19016e0338e6fe577270d009ac2b7a1d6'
fetch test_neural_baselines.py '0039343c2c7140c6672ba9050107a0b100092e35fc207eb5adecd410332e0f28'

JOBS=(); RELEASED=0
cleanup() {
  local rc=$?
  if (( RELEASED == 0 && ${#JOBS[@]} > 0 )); then
    echo "Submission failed; cancelling only new IDs: ${JOBS[*]}" >&2
    scancel "${JOBS[@]}" || true
  fi
  return "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
stage() {
  local step="$1" runid="$2";shift 2
  sbatch --parsable --partition=longq --qos=limit --no-requeue \
    --nodes=1 --ntasks=1 --chdir="$ROOT" \
    --export="ALL,HC_N_STAGE=$step,HC_N_RUNID=$runid,HC_N_SOURCE=$CODE,HC_N_REV=$REV" \
    "$@" <<'SBATCH_BODY'
#!/usr/bin/env bash
set -euo pipefail
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && -n "${SLURMD_NODENAME:-}" ]]
[[ "$SLURMD_NODENAME" != login* && "$SLURMD_NODENAME" != logon* ]]
ROOT="$HOME/hpc/hydrocast-llm"
PY="$ROOT/.venv-hydrocast-dev-py39/bin/python"
S="$HC_N_SOURCE"
[[ "$S" == "$ROOT/paper_neural_baselines/versions/$HC_N_REV" ]]
for ITEM in \
  'neural_baselines.py:cba2e0926c03cb28893b6284deaadb1494c622adb0038c7082950e0b5cacb592' \
  'paper_tables.py:621a69ecfd65b5193fe2cd3c84ba0ad19016e0338e6fe577270d009ac2b7a1d6' \
  'test_neural_baselines.py:0039343c2c7140c6672ba9050107a0b100092e35fc207eb5adecd410332e0f28'; do
  FILE="${ITEM%%:*}";DIGEST="${ITEM#*:}"
  [[ "$(sha256sum "$S/$FILE" | awk '{print $1}')" == "$DIGEST" ]] || {
    echo "Pinned source changed: $FILE" >&2;exit 1;
  }
done
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONPATH="$S"
DSET="$ROOT/results/reference_gpt2_water_3129357/dataset.json"
FEATURES="$("$PY" - "$DSET" <<'PYTHON'
import json,sys
from pathlib import Path
meta=json.loads(Path(sys.argv[1]).read_text())
p=Path(meta['baseline'])/'features'
if not (p/'summary.json').is_file():raise SystemExit('Frozen A1 features not found: '+str(p))
print(p)
PYTHON
)"
CLASSICAL="$ROOT/results/paper_baselines_3152331/paper_table_validation_overall.csv"
[[ -s "$CLASSICAL" ]]
echo "NEURAL_STAGE $HC_N_STAGE job=$SLURM_JOB_ID host=$SLURMD_NODENAME cpus=$SLURM_CPUS_PER_TASK features=$FEATURES"
case "$HC_N_STAGE" in
  preflight)
    cd "$S"
    "$PY" -u -m unittest -q test_neural_baselines
    "$PY" -u "$S/neural_baselines.py" preflight --features "$FEATURES"
    ;;
  classical_paper)
    RUN="$ROOT/results/neural_paper_classical_${HC_N_RUNID}"
    "$PY" -u "$S/paper_tables.py" --classical "$CLASSICAL" --out "$RUN"
    ;;
  fit)
    IDX="${SLURM_ARRAY_TASK_ID:?Missing task ID}"
    [[ "$IDX" =~ ^[0-9]+$ && "$IDX" -lt 180 ]]
    CODES=(TEMP EC pH DO NO3N NO2N TP TRP TSS TN)
    MODELS=(LSTM GRU TemporalCNN TransformerEncoder MLP DLinearStyle)
    SEEDS=(42 123 2026)
    C="${CODES[$(( IDX / 18 ))]}"
    M="${MODELS[$(( (IDX % 18) / 3 ))]}"
    SEED="${SEEDS[$(( IDX % 3 ))]}"
    RUN="$ROOT/results/neural_baselines_${SLURM_ARRAY_JOB_ID}"
    "$PY" -u "$S/neural_baselines.py" fit --features "$FEATURES" \
      --out "$RUN/$C/$M/$SEED" --constituent "$C" --model "$M" \
      --seed "$SEED" --cpus "$SLURM_CPUS_PER_TASK"
    ;;
  report)
    RUN="$ROOT/results/neural_baselines_${HC_N_RUNID}"
    "$PY" -u "$S/paper_tables.py" --classical "$CLASSICAL" \
      --neural-run "$RUN" --features "$FEATURES" \
      --out "$RUN/manuscript_tables"
    ;;
  *) echo 'Unknown stage' >&2;exit 1;;
esac
SBATCH_BODY
}
PRAW="$(stage preflight self --hold --job-name=hc_neural_preflight \
  --cpus-per-task=2 --mem=12G --time=00:30:00 \
  --output="$ROOT/logs/hc_neural_preflight_%j.out" \
  --error="$ROOT/logs/hc_neural_preflight_%j.err")"
PREFLIGHT="${PRAW%%;*}";[[ "$PREFLIGHT" =~ ^[0-9]+$ ]];JOBS+=("$PREFLIGHT")
FRAW="$(stage fit self --job-name=hc_neural_fit --array="0-179%$MAX_PARALLEL" \
  --cpus-per-task=8 --mem=24G --time=4-00:00:00 \
  --dependency="afterok:$PREFLIGHT" --kill-on-invalid-dep=yes \
  --output="$ROOT/logs/hc_neural_fit_%A_%a.out" \
  --error="$ROOT/logs/hc_neural_fit_%A_%a.err")"
FIT="${FRAW%%;*}";[[ "$FIT" =~ ^[0-9]+$ ]];JOBS+=("$FIT")
CRAW="$(stage classical_paper "$FIT" --job-name=hc_neural_paper \
  --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --dependency="afterok:$PREFLIGHT" --kill-on-invalid-dep=yes \
  --output="$ROOT/logs/hc_neural_paper_%j.out" \
  --error="$ROOT/logs/hc_neural_paper_%j.err")"
CPAPER="${CRAW%%;*}";[[ "$CPAPER" =~ ^[0-9]+$ ]];JOBS+=("$CPAPER")
RRAW="$(stage report "$FIT" --job-name=hc_neural_report \
  --cpus-per-task=4 --mem=16G --time=02:00:00 \
  --dependency="afterok:$FIT" --kill-on-invalid-dep=yes \
  --output="$ROOT/logs/hc_neural_report_%j.out" \
  --error="$ROOT/logs/hc_neural_report_%j.err")"
REPORT="${RRAW%%;*}";[[ "$REPORT" =~ ^[0-9]+$ ]];JOBS+=("$REPORT")
FILE="$ROOT/results/neural_baselines_${FIT}_jobs.tsv"
(set -o noclobber;printf 'preflight\t%s\nfit_array\t%s\nclassical_paper\t%s\ncombined_paper\t%s\n' \
  "$PREFLIGHT" "$FIT" "$CPAPER" "$REPORT" > "$FILE")
scontrol release "$PREFLIGHT"
RELEASED=1
printf 'NEURAL_PAPER_CAMPAIGN_SUBMITTED preflight=%s fit=%s classical_table=%s combined_report=%s\n' \
  "$PREFLIGHT" "$FIT" "$CPAPER" "$REPORT"
printf 'COMPUTE: 180 full-data fits (10 constituents x 6 architectures x 3 seeds); 8 CPUs per fit; maximum concurrent CPUs %s.\n' "$((MAX_PARALLEL*8))"
printf 'OUTPUT: %s/results/neural_baselines_%s\n' "$ROOT" "$FIT"
printf 'CLASSICAL PAPER TABLE: %s/results/neural_paper_classical_%s/paper_table_part_1.html\n' "$ROOT" "$FIT"
printf 'MONITOR: squeue -j %s,%s,%s,%s\n' "$PREFLIGHT" "$FIT" "$CPAPER" "$REPORT"
printf 'Source: https://github.com/rtqayyum/hydrocast-llm/tree/%s/paper_neural_baselines\n' "$REV"