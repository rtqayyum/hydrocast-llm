#!/usr/bin/env bash
#SBATCH --job-name=hc_dev_contract
#SBATCH --partition=longq
#SBATCH --qos=limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --dependency=singleton
#SBATCH --no-requeue
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
: "${SLURMD_NODENAME:?No compute allocation}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]]
case "$SLURMD_NODENAME" in login*|logon*) echo 'Refusing login-node execution'; exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PY="$ROOT/.venv-ml-cpu-py39/bin/python"
PANEL="$ROOT/results/reference_panel_index_3129326"
OUT="$ROOT/results/reference_development_contract_${SLURM_JOB_ID}"
CODE="$ROOT/results/reference_development_code_${SLURM_JOB_ID}"
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "DEVELOPMENT_CONTRACT_FAILED: $RC OUTPUT=$OUT; inputs preserved" >&2; fi' EXIT
echo "COMPUTE_HOST: $(hostname) JOB: $SLURM_JOB_ID"
echo "PANEL: $PANEL"
echo "OUTPUT: $OUT"
test -x "$PY"
test -f "$PANEL/summary.json"
mkdir -m 700 "$CODE"
"$PY" - "$CODE" <<'PYTHON'
import hashlib
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

folder = Path(sys.argv[1])
revision = "848e5bb6bb74e7813f14d32898078aecf6a63d69"
url = ("https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/"
       + revision + "/src/hydrocast/development_contract.py")
expected = "a8158f704fd7ad9286063f383f801511bf4afbd451420b7e3a83c9fcc9b03eef"
for attempt in range(3):
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            code = response.read(1024 * 1024 + 1)
        break
    except (urllib.error.URLError, TimeoutError) as exc:
        if attempt == 2:
            raise SystemExit("Code retrieval failed before processing: " + str(exc))
        time.sleep(2)
if len(code) > 1024 * 1024 or hashlib.sha256(code).hexdigest() != expected:
    raise SystemExit("Code checksum mismatch; not executed")
path = folder / "development_contract.py"
compile(code, str(path), "exec")
with path.open("xb") as stream:
    stream.write(code)
(folder / "source_revision.txt").write_text(revision + "\n")
print("DEVELOPMENT_CODE_VERIFIED", expected, flush=True)
PYTHON
"$PY" -u "$CODE/development_contract.py" --root "$ROOT" --panel "$PANEL" --out "$OUT"
cp -- "$0" "$OUT/job.sbatch"
echo '========== CANDIDATE ROLE COUNTS =========='
cat "$OUT/candidate_role_counts.csv"
echo "DEVELOPMENT_CONTRACT_JOB_COMPLETE: $OUT"
