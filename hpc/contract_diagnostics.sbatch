#!/usr/bin/env bash
#SBATCH --job-name=hc_contract_diag
#SBATCH --partition=longq
#SBATCH --qos=limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PY="$ROOT/.venv-ml-cpu-py39/bin/python"
INPUT="$ROOT/results/reference_development_contract_3129343"
OUT="$ROOT/results/reference_contract_diagnostics_${SLURM_JOB_ID}"
CODE="$ROOT/results/reference_contract_diag_code_${SLURM_JOB_ID}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "CONTRACT_DIAGNOSTIC_FAILED: $RC; inputs preserved" >&2; fi' EXIT
echo "COMPUTE_HOST: $(hostname) JOB: $SLURM_JOB_ID"
test -x "$PY"
test -f "$INPUT/summary.json"
mkdir -m 700 "$CODE"
"$PY" - "$CODE" <<'PY'
import hashlib
from pathlib import Path
import sys
import urllib.request
folder = Path(sys.argv[1])
revision = "227b907911eef6912b0735754ad815f5d80e4e2d"
expected = "79a9e33f6f343e8f720b0f6473f63bbf4a8eb150f8c929944979b02aa94baf59"
url = ("https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/"
       + revision + "/src/hydrocast/contract_diagnostics.py")
with urllib.request.urlopen(url, timeout=45) as stream:
    source = stream.read(1024 * 1024 + 1)
if len(source) > 1024 * 1024 or hashlib.sha256(source).hexdigest() != expected:
    raise SystemExit("Code verification failed; not executed")
path = folder / "contract_diagnostics.py"
compile(source, str(path), "exec")
with path.open("xb") as stream:
    stream.write(source)
print("DIAGNOSTIC_CODE_VERIFIED", expected, flush=True)
PY
"$PY" -u "$CODE/contract_diagnostics.py" --contract "$INPUT" --out "$OUT"
cp -- "$0" "$OUT/job.sbatch"
for NAME in reservation_attribution.csv seed_counts.csv reservation_link_stages.csv calendar_capacity.csv; do
    echo "========== $NAME =========="
    cat "$OUT/$NAME"
done
echo "CONTRACT_DIAGNOSTIC_JOB_COMPLETE: $OUT"
