#!/usr/bin/env python3
"""Guard the reviewed recovery submitter without altering its numeric pipeline.

Try the original lock in the owning Python process. If it fails, probe newly
created private files. A file-specific contention is never bypassed. Only a
reproducible fresh-file advisory-lock failure permits the directory-guard path.
No lock deletion, process killing, automatic stale-guard stealing, or raw scan.
"""
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

SUBMIT_BLOB = "54235410e5b436baf919989fbe919f04f1d3aa1a"
LOCK_LINES = '''exec 9>"$ROOT/results/.reference_ledger_submit.lock"
flock -n 9 || { echo 'Another ledger submission is in progress.'; exit 1; }
'''
CODE_LINE = 'CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepared_script(source):
    digest = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    if digest != SUBMIT_BLOB:
        raise RuntimeError("Recovery submitter differs from the reviewed version")
    text = source.decode("utf-8")
    if text.count(LOCK_LINES) != 1 or text.count(CODE_LINE) != 1:
        raise RuntimeError("Unexpected submitter structure")
    return text.replace(CODE_LINE, 'CODE="$1"', 1).replace(LOCK_LINES, "", 1)


def try_lock(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return {"acquired": True}
    except OSError as exc:
        return {"acquired": False, "errno": exc.errno, "error": str(exc)}


def fresh_probe(results):
    """A unique private file cannot be a leftover ledger lock."""
    fd, name = tempfile.mkstemp(prefix=".hc_private_lock_probe_", dir=str(results))
    try:
        result = try_lock(fd)
        result["private_file"] = name
        return result
    finally:
        os.close(fd)
        os.unlink(name)  # Only this function's new private probe, never the ledger lock.


def choose_lock(fd, results, audit):
    audit["original_lock"] = try_lock(fd)
    if audit["original_lock"]["acquired"]:
        audit["backend"] = "directory_guard_plus_native_original_flock"
        return
    audit["fresh_file_probes"] = [fresh_probe(results), fresh_probe(results)]
    if any(p["acquired"] for p in audit["fresh_file_probes"]):
        audit["decision"] = "stop_original_path_contention"
        raise RuntimeError(
            "Original lock is unavailable but a fresh-file lock works. "
            "A remote holder or per-file lock state remains possible. "
            "Nothing submitted; ask HPC support to inspect this exact lock path."
        )
    allowed = {errno.EAGAIN, errno.EACCES, errno.ENOSYS, errno.ENOLCK,
               errno.EOPNOTSUPP, errno.ENOTSUP}
    failures = [audit["original_lock"]] + audit["fresh_file_probes"]
    if any(p.get("errno") not in allowed for p in failures):
        audit["decision"] = "stop_unexpected_lock_error"
        raise RuntimeError("Unexpected locking error; nothing submitted")
    audit["backend"] = "directory_guard_after_two_fresh_file_lock_failures"
    audit["remote_legacy_holder_ruled_out"] = False
    print("FRESH_FILE_FLOCK_FAILURE_REPRODUCED; using the directory guard", flush=True)


def check_idle(root):
    result = subprocess.run(
        ["squeue", "-h", "-u", str(os.getuid()), "-o", "%j"],
        check=True, text=True, capture_output=True, timeout=30
    )
    active = [v for v in result.stdout.splitlines() if v.strip().startswith("hc_weekly_")]
    if active:
        raise RuntimeError("Weekly jobs already active; no duplicate submission: " + str(active))
    latest = root / "results/reference_ledger_recovery_latest.txt"
    if latest.exists() or latest.is_symlink():
        raise RuntimeError("A recovery is already registered; use its report, not another submission: " + str(latest))
    prior = sorted(p for p in (root / "results").glob("reference_ledger_recovery_*") if p.is_dir())
    if prior:
        raise RuntimeError("An earlier recovery directory needs reconciliation; no duplicate: " + str(prior))


def main():
    code = Path(__file__).resolve().parents[1]
    root = Path(os.environ.get("HC_PROJECT_ROOT", str(Path.home() / "hpc/hydrocast-llm"))).resolve()
    parent = Path(os.environ.get("HC_LEDGER_RECOVERY_PARENT", str(root / "results/reference_ledger_tr5cCD"))).resolve()
    if parent.parent != root / "results" or not (parent / "scan.json").is_file():
        raise RuntimeError("Missing or unexpected completed parent scan")
    text = prepared_script((code / "scripts/submit_ledger_numeric_recovery.sh").read_bytes())
    subprocess.run(["bash", "-n", "-c", text], check=True)
    results = root / "results"
    guard = results / ".reference_ledger_portable_submit.d"
    try:
        guard.mkdir(mode=0o700)
    except FileExistsError:
        raise RuntimeError("Submission guard already exists; not stealing it. Inspect: " + str(guard / "owner.json"))
    audit = {"host": socket.gethostname(), "pid": os.getpid(), "started_utc": stamp(),
             "parent": str(parent), "old_lock_deleted": False,
             "new_predictions": False, "raw_rescan": False}
    owner = guard / "owner.json"
    report = results / "ledger_submission_probe.json"
    fd = None
    release_guard = True
    try:
        write_json(owner, audit)
        check_idle(root)
        lock = results / ".reference_ledger_submit.lock"
        fd = os.open(str(lock), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        audit["original_lock_path"] = str(lock)
        choose_lock(fd, results, audit)
        write_json(report, audit)
        print("SUBMISSION_GUARD_READY:", audit["backend"], flush=True)
        check_idle(root)
        env = dict(os.environ)
        env.update(HC_PROJECT_ROOT=str(root), HC_LEDGER_RECOVERY_PARENT=str(parent),
                   HC_PYTHON=sys.executable, PYTHONNOUSERSITE="1")
        for key in ("PYTHONPATH", "PYTHONHOME", "HC_LEDGER_RESUME_RUN"):
            env.pop(key, None)
        # Keep the lock-owning process alive for the entire existing launcher.
        # Do not leak its lock descriptor into sbatch or other child processes.
        release_guard = False
        result = subprocess.run(
            ["bash", "-c", text, "hydrocast-guarded-submission", str(code)],
            env=env, cwd=str(root), close_fds=True
        )
        release_guard = True
        audit["submitter_exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError("Submitter returned nonzero; inspect recorded jobs before retrying")
        run = Path((results / "reference_ledger_recovery_latest.txt").read_text().strip()).resolve()
        if run.parent != results:
            raise RuntimeError("Unexpected recovery output path")
        write_json(run / "submission_guard.json", audit)
        print("GUARDED_RECOVERY_SUBMISSION_COMPLETE", flush=True)
    except BaseException as exc:
        audit["error"] = str(exc)
        raise
    finally:
        audit["finished_utc"] = stamp()
        write_json(report, audit)
        if fd is not None:
            os.close(fd)
        if release_guard:
            if owner.exists():
                owner.unlink()
            guard.rmdir()
        else:
            print("Submission interrupted; guard preserved for inspection:", guard, file=sys.stderr)
        print("LOCK_DIAGNOSTIC_REPORT:", report, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print("STOP:", exc, file=sys.stderr)
        sys.exit(1)
