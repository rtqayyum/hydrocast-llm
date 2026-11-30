#!/usr/bin/env bash
#SBATCH --job-name=hc_panel_index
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
case "$SLURMD_NODENAME" in login*|logon*) exit 1;; esac
ROOT="$HOME/hpc/hydrocast-llm"
cd "$ROOT"
PY="$ROOT/.venv-ml-cpu-py39/bin/python"
LEDGER="$ROOT/results/reference_ledger_compute_3129323"
R="$ROOT/results/reference_panel_index_${SLURM_JOB_ID}"
CODE="$ROOT/results/reference_panel_code_${SLURM_JOB_ID}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'RC=$?; if (( RC != 0 )); then echo "PANEL_INDEX_JOB_FAILED: $RC RUN=$R" >&2; fi' EXIT
echo "COMPUTE_HOST: $(hostname) JOB: $SLURM_JOB_ID"
echo "LEDGER: $LEDGER"
echo "OUTPUT: $R"
test -x "$PY"
test -f "$LEDGER/summary.json"
mkdir -m 700 "$CODE"
# Only a small pinned source file is downloaded; no data, packages, or Git.
"$PY" - "$CODE" <<'PYTHON'
import hashlib
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

out = Path(sys.argv[1]) / 'panel_index.py'
revision = 'e757741756a70b5d565ce93f7889afe53d2a0b6f'
url = ('https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/'
       + revision + '/src/hydrocast/panel_index.py')
expected = '79a17676b7354a00ef32a80fc97ca64605321887bb4daa465a5f9a65e2ba1f39'
for attempt in range(3):
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            source = response.read(1024 * 1024 + 1)
        break
    except (urllib.error.URLError, TimeoutError) as exc:
        if attempt == 2:
            raise SystemExit('Source download failed before data processing: ' + str(exc))
        time.sleep(2)
if len(source) > 1024 * 1024 or hashlib.sha256(source).hexdigest() != expected:
    raise SystemExit('Code checksum mismatch; source was not executed')
compile(source, str(out), 'exec')
with out.open('xb') as stream:
    stream.write(source)
(out.parent / 'source_revision.txt').write_text(revision + '\n')
print('PANEL_CODE_VERIFIED', expected, flush=True)
PYTHON
"$PY" -u "$CODE/panel_index.py" --ledger "$LEDGER" --out "$R"
cp -- "$0" "$R/job.sbatch"
cat "$R/summary.json"
echo
cat "$R/constituent_year_support.csv"
echo "REGIONAL_PANEL_JOB_COMPLETE: $R"
