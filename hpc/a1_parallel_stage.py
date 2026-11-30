"""Run unchanged A1 science in separate compute jobs (prepare, constituent, report).

Ten independent constituent tasks may each request 40 CPUs and 128 GiB. This is
campaign parallelism, NOT a distributed single-estimator implementation. The
preparation and report stages run once. No old locks or shared latest pointers.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

CORE = ("TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN")
REVISION = "e95cf9646c51030d5fc707d91cca43e17ccf0439"
SOURCES = {
    "represented_contract.py": "9361d9b1002d66cd95546b3b07aad3328c35e1b6ad154f58459c4fbd18fb7fbd",
    "train_baselines.py": "7ea3da16e0fbf88e79da745c73c8505bfa8d9a4aa4b54552560f4b96e7158949",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    # Each job owns a unique filename. Never replace existing products.
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def context(stage, parent):
    job = os.environ.get("SLURM_JOB_ID", "")
    node = os.environ.get("SLURMD_NODENAME", "")
    require(job.isdigit() and node and not node.lower().startswith(("login", "logon")),
            "Execute only in a Slurm compute allocation")
    require(os.environ.get("SLURM_JOB_NUM_NODES", "1") == "1", "One node per array task required")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    require(cpus >= 1, "No allocated CPUs")
    require(stage in ("prepare", "fit", "report"), "Unknown stage")
    if stage == "prepare":
        require(parent in ("self", job), "Preparation parent must be its own job ID")
        parent = job
    else:
        require(parent.isdigit(), "Invalid preparation job ID")
    root = Path(os.environ.get("HC_PROJECT_ROOT", str(Path.home() / "hpc/hydrocast-llm"))).resolve()
    require((root / "results").is_dir() and (root / "logs").is_dir(), "Project directories missing")
    run = root / "results" / ("reference_training_a1_parallel_" + parent)
    contract = root / "results" / ("reference_contract_a1_parallel_" + parent)
    return root, run, contract, job, cpus


def fetch_sources(folder):
    folder.mkdir()
    for name, expected in SOURCES.items():
        url = "https://raw.githubusercontent.com/rtqayyum/hydrocast-llm/" + REVISION + "/src/hydrocast/" + name
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=45) as response:
                    body = response.read(1024 * 1024 + 1)
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2)
        require(len(body) <= 1024 * 1024 and hashlib.sha256(body).hexdigest() == expected,
                "Pinned source mismatch: " + name)
        compile(body, name, "exec")
        with (folder / name).open("xb") as stream:
            stream.write(body)
        print("CODE_VERIFIED", name, flush=True)


def verify_code(run):
    for name, expected in SOURCES.items():
        p = run / "code" / name
        require(p.is_file() and not p.is_symlink() and sha(p) == expected, "Code changed: " + name)


def call(script, *args):
    subprocess.run([sys.executable, "-u", str(script)] + [str(x) for x in args], check=True)


def ready(run, contract):
    r = load(run / "preparation_complete.json")
    require(r["status"] == "parallel_preparation_complete" and r["contract"] == str(contract),
            "Preparation missing or wrong")
    for path, expected in r["inputs"].items():
        require(sha(path) == expected, "Prepared input changed: " + path)
    verify_code(run)


def execute(stage, parent):
    root, run, contract, job, cpus = context(stage, parent)
    os.chdir(root)
    print("COMPUTE_STAGE", stage, "HOST", socket.gethostname(), "JOB", job, "CPUS", cpus, flush=True)
    print("RUN:", run, flush=True)
    trainer = run / "code/train_baselines.py"
    if stage == "prepare":
        require(not run.exists() and not contract.exists(), "Run already exists; not overwriting")
        run.mkdir(mode=0o700)
        fetch_sources(run / "code")
        call(trainer, "preflight")
        call(run / "code/represented_contract.py", "--root", root,
             "--panel", root / "results/reference_panel_index_3129326",
             "--previous", root / "results/reference_development_contract_3129343",
             "--diagnostic", root / "results/reference_contract_diagnostics_3129344",
             "--out", contract, "--acknowledge-amendment", "A1_MAINBASIN_FIXED_CALENDAR")
        call(trainer, "prepare", "--contract", contract, "--out", run / "features")
        verify_code(run)
        feature_summary = load(run / "features/summary.json")
        require(feature_summary["status"] == "baseline_features_complete" and
                feature_summary["full_eligible_training_used"] and not feature_summary["query_targets_materialized"],
                "Feature contract differs")
        (run / "models").mkdir()
        save(run / "preparation_complete.json", {
            "status": "parallel_preparation_complete", "contract": str(contract),
            "preparation_job": job, "source_revision": REVISION,
            "training_rows": feature_summary["training_rows"],
            "validation_rows": feature_summary["validation_rows"],
            "inputs": {str(p): sha(p) for p in (contract / "summary.json", run / "features/summary.json")},
            "science_or_hyperparameters_changed": False, "source_code_hashes": SOURCES,
            "constituent_tasks": len(CORE), "llm_training": False,
        })
        print("PARALLEL_PREPARATION_COMPLETE", flush=True)
    elif stage == "fit":
        ready(run, contract)
        task = os.environ.get("SLURM_ARRAY_TASK_ID", "")
        require(task.isdigit() and 0 <= int(task) < len(CORE), "Invalid constituent task")
        code = CORE[int(task)]
        output = run / "models" / code
        require(not output.exists(), "Model output already exists; preserve it and do not duplicate fitting")
        call(trainer, "preflight")
        print("PARALLEL_CONSTITUENT_START", code, "FOREST_WORKERS", cpus, flush=True)
        call(trainer, "fit", "--data", run / "features", "--out", output,
             "--constituent", code, "--workers", cpus)
        s = load(output / "summary.json")
        require(s["status"] in ("baseline_training_complete", "skipped_insufficient_support"), "Incomplete constituent")
        save(run / ("allocation_" + code + ".json"), {
            "job_id": job, "array_id": os.environ.get("SLURM_ARRAY_JOB_ID"), "array_task": int(task),
            "constituent": code, "host": socket.gethostname(), "allocated_cpus": cpus,
            "random_forest_workers": cpus, "blas_threads": 1,
            "status": s["status"], "elapsed_is_not_walltime_limit": True,
        })
        print("PARALLEL_CONSTITUENT_COMPLETE", code, flush=True)
    else:
        ready(run, contract)
        allocations = []
        for code in CORE:
            s = load(run / "models" / code / "summary.json")
            require(s["status"] in ("baseline_training_complete", "skipped_insufficient_support"),
                    "Missing or failed constituent: " + code)
            allocations.append(load(run / ("allocation_" + code + ".json")))
        call(trainer, "report", "--data", run / "features", "--models", run / "models", "--out", run / "report")
        save(run / "parallel_execution.json", {
            "status": "parallel_classical_training_complete", "report_job": job,
            "allocations": allocations, "all_ten_tasks_completed": True,
            "single_estimator_distributed_across_nodes": False,
            "source_revision": REVISION, "science_or_hyperparameters_changed": False,
            "llm_trained": False,
        })
        print((run / "report/summary.json").read_text(), flush=True)
        print((run / "report/validation_metrics.csv").read_text(), flush=True)
        print("PARALLEL_TRAINING_CAMPAIGN_COMPLETE:", run, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "report"))
    parser.add_argument("parent", help="preparation job ID, or self for prepare")
    args = parser.parse_args()
    execute(args.stage, args.parent)


if __name__ == "__main__":
    main()
