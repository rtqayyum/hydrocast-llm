#!/usr/bin/env bash
#SBATCH --job-name=hc_weekly_compute
#SBATCH --partition=longq
#SBATCH --qos=limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --dependency=singleton
#SBATCH --no-requeue
set -euo pipefail

: "${SLURM_JOB_ID:?Run this file through sbatch, not bash on a login node}"
: "${SLURMD_NODENAME:?No Slurm compute-node context}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]]
case "$SLURMD_NODENAME" in login*|logon*) echo 'Refusing login-node execution'; exit 1;; esac

ROOT="${HC_PROJECT_ROOT:-$HOME/hpc/hydrocast-llm}"
cd "$ROOT"
ROOT="$PWD"
CODE="$ROOT/.code/ledger-numeric-fix-v1"
PARENT="$ROOT/results/reference_ledger_tr5cCD"
R="$ROOT/results/reference_ledger_compute_${SLURM_JOB_ID}"
PY="$ROOT/.venv-ml-cpu-py39/bin/python"

unset PYTHONPATH PYTHONHOME
unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export R PY

trap 'RC=$?; if (( RC != 0 )); then echo "COMPUTE_RECOVERY_FAILED: exit=$RC RUN=$R; partial outputs preserved" >&2; fi' EXIT

echo "COMPUTE_HOST: $(hostname) SLURM_NODE: $SLURMD_NODENAME JOB: $SLURM_JOB_ID"
echo "RUN: $R"
test -x "$PY"
# Verify the two files actually used, without requiring the git executable.
"$PY" - "$CODE" <<'VERIFY_CODE'
import hashlib
import sys
from pathlib import Path

code = Path(sys.argv[1])
expected = {
    "scripts/ledger_numeric_recovery.py":
        "abb4275faeb8bfcdfc0544fd3c80445f17b33b56",
    "src/hydrocast/ledger.py":
        "20195c3aa60b3c683a4a80440ac7b4da71451bca",
}
for relative, wanted in expected.items():
    path = code / relative
    if path.is_symlink() or not path.is_file():
        raise SystemExit("Missing file or unexpected symlink: " + str(path))
    data = path.read_bytes()
    actual = hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    ).hexdigest()
    if actual != wanted:
        raise SystemExit("Source fingerprint mismatch: " + str(path))
    print("SOURCE_FILE_VERIFIED:", relative, flush=True)
print("CODE_VERIFIED_WITHOUT_GIT", flush=True)
VERIFY_CODE

test -d "$PARENT/raw"
sha256sum -c "$PARENT/software_SHA256SUMS.txt"
# A job-specific directory: never change a shared latest-run pointer or the old lock.
mkdir -m 700 "$R"
"$PY" -u "$CODE/scripts/ledger_numeric_recovery.py" fork \
    --root "$ROOT" --parent "$PARENT" --out "$R" --code "$CODE"
cp -- "$0" "$R/compute_job.sbatch"

"$PY" - "$R" <<'PYTHON'
import json
import os
import socket
import sys
from pathlib import Path
r = Path(sys.argv[1])
a = json.loads((r / 'numeric_recovery.json').read_text())
pilots, rest = a['pilot_indices'], a['remaining_indices']
if (not pilots or not rest or
        any(type(i) is not int or i < 0 for i in pilots + rest) or
        sorted(pilots + rest) != list(range(a['all_partitions_rebuilt']))):
    raise RuntimeError('Invalid or overlapping partition schedule')
for field in ('raw_archive_rescanned', 'raw_shards_rewritten', 'parent_modified',
              'old_derived_outputs_imported', 'eligibility_or_date_policy_changed'):
    if a[field] is not False:
        raise RuntimeError('Unexpected recovery policy: ' + field)
cpus = int(os.environ['SLURM_CPUS_PER_TASK'])
if cpus < 1:
    raise RuntimeError('No allocated CPUs')
for name, values in [('pilot_tasks.txt', pilots), ('remaining_tasks.txt', rest)]:
    (r / name).write_text(''.join(f'{i}\n' for i in values))
(r / 'workers.txt').write_text(str(min(8, cpus)) + '\n')
(r / 'compute_execution.json').write_text(json.dumps({
    'source_verification': 'pinned-content-blobs-without-git',
    'numeric_helper_revision': '17291121ebe4b6b6105cec743e6922383c6ff430',
    'job_id': os.environ['SLURM_JOB_ID'], 'host': socket.gethostname(),
    'workers': min(8, cpus), 'allocated_cpus': cpus,
    'parent_run': a['parent_run'], 'job_specific_outputs': True,
    'old_submission_lock_accessed': False,
    'shared_latest_pointers_modified': False,
    'raw_archive_rescanned': False
}, indent=2) + '\n')
print('COMPUTE_RECOVERY_PREPARED', a['all_partitions_rebuilt'], flush=True)
PYTHON

cat > "$R/one_partition.sh" <<'WORKER'
#!/usr/bin/env bash
set -euo pipefail
IDX="$1"
if "$PY" -u "$R/code/ledger.py" reduce --run "$R" --index "$IDX" \
    > "$R/reduce_${IDX}.out" 2> "$R/reduce_${IDX}.err"; then
    echo "PARTITION_OK $IDX"
else
    echo "PARTITION_FAILED $IDX; inspect $R/reduce_${IDX}.err" >&2
    tail -20 "$R/reduce_${IDX}.err" >&2
    exit 1
fi
WORKER
bash -n "$R/one_partition.sh"
sha256sum "$R/code/ledger.py" "$R/code/config.json" "$R/manifest.json" \
    "$R/scan.json" "$R/numeric_recovery.json" "$R/compute_job.sbatch" \
    "$R/one_partition.sh" "$R/pilot_tasks.txt" "$R/remaining_tasks.txt" \
    > "$R/compute_SHA256SUMS.txt"
WORKERS=$(cat "$R/workers.txt")
PILOT_WORKERS=$(( WORKERS < 2 ? WORKERS : 2 ))

# Finish every process in a wave before starting another or reporting failure.
wait_wave() {
    local PID FAILED=0
    for PID in "${PIDS[@]}"; do
        if ! wait "$PID"; then FAILED=1; fi
    done
    PIDS=()
    return "$FAILED"
}
run_group() {
    local LIST="$1" WIDTH="$2" IDX
    PIDS=()
    while IFS= read -r IDX; do
        bash "$R/one_partition.sh" "$IDX" &
        PIDS+=("$!")
        if (( ${#PIDS[@]} >= WIDTH )); then wait_wave; fi
    done < "$LIST"
    wait_wave
}
echo '========== CORRECTED PILOT PARTITIONS =========='
run_group "$R/pilot_tasks.txt" "$PILOT_WORKERS"
echo '========== REMAINING PARTITIONS =========='
run_group "$R/remaining_tasks.txt" "$WORKERS"
echo '========== RECONCILIATION =========='
sha256sum -c "$R/compute_SHA256SUMS.txt"
"$PY" -u "$R/code/ledger.py" merge --run "$R" > "$R/merge.out" 2> "$R/merge.err" || {
    tail -40 "$R/merge.err" >&2; exit 1;
}
sha256sum -c "$PARENT/software_SHA256SUMS.txt"
cat "$R/summary.json"
printf '\n'
cat "$R/core_reconstruction.csv"
echo "COMPUTE_LEDGER_RECOVERY_COMPLETE: $R"
