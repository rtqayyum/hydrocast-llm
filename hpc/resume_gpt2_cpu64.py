"""Checkpoint-safe compute-only handoff of HydroCast campaign 3129357.

Does not alter training policy, base sources, inputs, or original checkpoints.
CPU allocation is enlarged; disposable timing trials select the thread count.
"""
import argparse
import builtins
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

OLD_JOBS = {"3129358": "hc_gpt2_global", "3129359": "hc_gpt2_regional", "3129360": "hc_gpt2_report"}
SEEDS = (42, 123, 2026)
SOURCES = {
    "utp_water_model.py": "2cb75d284a2a9b20a579780242e0f2fff5f8f7b7b6a47647c026f3255d265a48",
    "utp_water_training.py": "b6e7b72c3ae2455ba484a93de063db907e8dfc8efc77fd5fa5cdb621d439694b",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def verified(path, wanted):
    require(sha(path) == wanted, "Checksum mismatch: " + str(path))
    return Path(path)


def queue():
    result = subprocess.run(["squeue", "-r", "-h", "-u", os.environ["USER"],
                             "-o", "%i|%j|%T"], check=True, text=True, capture_output=True)
    matched = []
    for line in result.stdout.splitlines():
        job, name, state = (v.strip() for v in line.split("|", 2))
        base = job.split("_", 1)[0]
        if base in OLD_JOBS:
            require(name == OLD_JOBS[base], "Refusing job-name mismatch: " + line)
            matched.append((base, job, state))
    return matched


def no_active_descendants(records):
    for base, _, state in records:
        if base in ("3129359", "3129360"):
            require(state == "PENDING", "Regional/report work already started; no automatic handoff")


def copy_checkpoint(source, dest):
    """Copy a verified byte snapshot; a racing write fails and is retried."""
    side = source.with_suffix(".sha256.json")
    before = load(side)
    require(source.is_file() and not source.is_symlink(), "Unexpected checkpoint path")
    shutil.copyfile(source, dest)
    require(load(side) == before and sha(dest) == before["sha256"], "Checkpoint changed while copying")
    dump(dest.with_suffix(".sha256.json"), before)


def snapshot(source, dest, seed, identity):
    import torch
    dest.mkdir(exist_ok=True)
    states = {}
    for name in ("initial.pt", "last.pt", "best.pt"):
        copy_checkpoint(source / name, dest / name)
        states[name] = torch.load(dest / name, map_location="cpu", weights_only=True)
        require(states[name]["identity"] == {**identity, "seed": seed}, "Checkpoint identity mismatch")
        require("model" in states[name], "No model state")
    last, best = states["last.pt"], states["best.pt"]
    require(type(last["next_epoch"]) is int and last["next_epoch"] >= 1, "No completed epoch")
    require(1 <= best["epoch"] <= last["next_epoch"] and best["validation_mse"] == last["best"],
            "Best/last checkpoints are from different save transactions")
    require(all(k in last for k in ("optimizer", "torch_rng", "bad")), "Resume state is incomplete")
    completed = last["next_epoch"]
    log = source / "epochs.jsonl"
    records = []
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # A writer may still be appending a newer line.
            if int(record["epoch"]) <= completed:
                records.append(record)
    (dest / "epochs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return {"seed": seed, "completed_epochs": completed,
            "best_epoch": best["epoch"], "files": {p.name: sha(p) for p in dest.iterdir() if p.is_file()}}


def handoff(root, out):
    """All replacement jobs must be queued before this stage is released."""
    source = root / "results/reference_gpt2_water_3129357"
    for command in ("squeue", "scancel"):
        require(shutil.which(command), "Missing scheduler command on compute node: " + command)
    no_active_descendants(queue())
    require(not out.exists(), "Output already exists; do not submit twice")
    ready = load(source / "preparation_complete.json")
    for name, wanted in SOURCES.items():
        verified(source / name, wanted)
        require(ready["source_hashes"].get(name) == wanted, "Unexpected original source fingerprint")
    verified(source / "dataset.json", ready["dataset_sha256"])
    verified(source / "gpt2_model.safetensors", ready["backbone_sha256"])
    meta = load(source / "dataset.json")
    require(meta["training_cells"] == 2494605 and meta["validation_cells"] == 375133,
            "Prepared cohort differs from the submitted campaign")
    for name, field in (("policy.json", "policy_sha256"), ("panels.json", "panels_sha256"),
                        ("regional_panels.json", "regional_panels_sha256")):
        verified(source / name, meta[field])
    out.mkdir(mode=0o700)
    for name in (*SOURCES, "preparation_complete.json", "dataset.json", "policy.json", "panels.json", "regional_panels.json"):
        shutil.copyfile(source / name, out / name)
    for name in ("tiles", "gpt2_model.safetensors"):
        (out / name).symlink_to(source / name, target_is_directory=(name == "tiles"))
    for name in ("backbone.json", "source_revision.txt"):
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
    identity = {"dataset_sha256": ready["dataset_sha256"], "policy_sha256": meta["policy_sha256"],
                "mode": "global", "panel": None, "model_id": meta["model"]}
    snapshots = {}
    deadline = time.monotonic() + 3 * 3600
    while len(snapshots) != len(SEEDS):
        no_active_descendants(queue())
        for seed in SEEDS:
            if seed in snapshots:
                continue
            try:
                state = snapshot(source / ("global_seed%d" % seed), out / ("global_seed%d" % seed), seed, identity)
            except (OSError, ValueError, RuntimeError, KeyError, EOFError) as exc:
                print("WAITING_FOR_VERIFIED_EPOCH", seed, str(exc)[:180], flush=True)
            else:
                snapshots[seed] = state
                print("RESUME_SNAPSHOT_READY", json.dumps(state), flush=True)
        if len(snapshots) != len(SEEDS):
            require(time.monotonic() < deadline,
                    "No complete consistent checkpoint for every seed within three hours; old jobs not cancelled")
            time.sleep(30)
    # Recheck downstream status immediately before the only destructive action.
    active = queue()
    no_active_descendants(active)
    dump(out / "handoff_snapshot.json", {"source": str(source), "snapshots": list(snapshots.values()),
          "old_jobs": OLD_JOBS, "unsaved_batches_will_be_repeated": True})
    for job in ("3129360", "3129359", "3129358"):
        if any(row[0] == job for row in active):
            subprocess.run(["scancel", job], check=True)
            print("CANCELLED_OLD_CAMPAIGN_JOB", job, flush=True)
    deadline = time.monotonic() + 600
    while queue():
        require(time.monotonic() < deadline, "Old jobs have not terminated; new training remains blocked")
        time.sleep(5)
    for state in snapshots.values():
        for name, wanted in state["files"].items():
            verified(out / ("global_seed%d" % state["seed"]) / name, wanted)
    dump(out / "cpu_restart_ready.json", {"status": "verified_checkpoint_handoff_complete", "source": str(source),
         "training_cells": meta["training_cells"], "validation_cells": meta["validation_cells"],
         "global_cpus_per_job": 64, "old_outputs_modified": False,
         "source_code_modified": False, "optimizer_and_rng_restored": True,
         "mid_epoch_resume": False, "copied_epochs": {str(k): v["completed_epochs"] for k, v in snapshots.items()},
         "runner_sha256": sha(__file__)})
    print("CHECKPOINT_HANDOFF_COMPLETE", str(out), flush=True)


def import_trainer(run):
    ready = load(run / "preparation_complete.json")
    for name, expected in SOURCES.items():
        verified(run / name, expected)
    verified(run / "dataset.json", ready["dataset_sha256"])
    verified(run / "gpt2_model.safetensors", ready["backbone_sha256"])
    import sys
    sys.path.insert(0, str(run))
    return importlib.import_module("utp_water_training")


def calibrate(t, data, run, seed, allocated):
    """Timing only: disposable model/optimizer, no validation-driven tuning."""
    import numpy as np
    import torch
    options = [v for v in (8, 16, 32, 40, 64) if v <= allocated]
    require(options, "Insufficient allocation")
    saved = t.checkpoint(run / ("global_seed%d/initial.pt" % seed))
    batches, _ = data.schedule(1)
    rng = np.random.default_rng(41017)
    keys = [batches[int(i)] for i in rng.choice(len(batches), min(16, len(batches)), replace=False)]
    timings = {n: [] for n in options}
    for repetition in range(2):
        for threads in (options if repetition == 0 else list(reversed(options))):
            torch.set_num_threads(threads)
            torch.manual_seed(12345)
            model = t.WaterUTP()
            model.load_state_dict(saved["model"], strict=True)
            model.stage(False); model.train()
            opt = torch.optim.Adam(model.parameters(), lr=t.POLICY["learning_rate"])
            for step, key in enumerate(keys[:2] + keys):
                if step == 2:
                    start = time.monotonic()
                x, y, mask, _, _, _ = data.batch(key, 1)
                opt.zero_grad(set_to_none=True)
                loss = t.masked_mse(model(torch.from_numpy(x)), torch.from_numpy(y), torch.from_numpy(mask))
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError("Nonfinite calibration gradient")
                opt.step()
            seconds = time.monotonic() - start
            timings[threads].append(seconds)
            print("CPU_TIMING", seed, threads, repetition + 1, "batches", len(keys), "seconds", round(seconds, 3), flush=True)
            del opt, model
            gc.collect()
    medians = {n: statistics.median(values) for n, values in timings.items()}
    selected = min(medians, key=medians.get)
    dump(run / ("global_seed%d/cpu_calibration.json" % seed), {
        "allocated_cpus": allocated, "selected_threads": selected, "seconds_by_threads": timings,
        "sampled_training_batches": len(keys), "timing_only_updates_discarded": True,
        "validation_used_for_thread_selection": False, "production_speedup_not_guaranteed": True})
    torch.set_num_threads(selected)
    print("CPU_THREADS_SELECTED", seed, selected, "allocated", allocated, flush=True)
    return selected


def progress(t):
    original_print, original_loss, original_eval = builtins.print, t.masked_mse, t.evaluate
    state = {"seen": 0, "began": time.monotonic(), "seed": None}
    def loss(pred, target, mask):
        state["seen"] += int(mask.sum())
        return original_loss(pred, target, mask)
    def emit(*args, **kwargs):
        original_print(*args, **kwargs)
        if not args:
            return
        if args[0] == "NEURAL_TRAINING_START":
            state.update(seed=args[1], mode=args[2], panel=args[3], total=args[4], seen=0, began=time.monotonic())
        elif args[0] == "NEURAL_PROGRESS":
            epoch, done, total = int(args[5]), int(args[7]), int(args[9])
            elapsed = time.monotonic() - state["began"]
            record = {"seed": state["seed"], "mode": state["mode"], "panel": state["panel"],
                "epoch": epoch, "batches_done": done, "batches_total": total,
                "batch_pct": round(100 * done / total, 2), "cells_done": state["seen"],
                "cells_total": state["total"], "elapsed_training_s": round(elapsed, 1),
                "estimated_training_remainder_s": round(elapsed / done * (total-done), 1),
                "eta_excludes_validation_and_checkpoints": True}
            original_print("HC_PROGRESS", json.dumps(record), flush=True)
        elif args[0] == "NEURAL_EPOCH_COMPLETE":
            state.update(seen=0, began=time.monotonic())
    def evaluate(model, data, batches, save_predictions=False):
        original_print("VALIDATION_START", state.get("seed"), "batches", len(batches), flush=True)
        started = time.monotonic()
        result = original_eval(model, data, batches, save_predictions)
        original_print("VALIDATION_COMPLETE", state.get("seed"), "cells", result[1],
                       "seconds", round(time.monotonic()-started, 1), flush=True)
        return result
    t.print, t.masked_mse, t.evaluate = emit, loss, evaluate


def archive_global(t, run, seed):
    source = run / ("global_seed%d" % seed)
    summary = load(source / "summary.json")
    require(summary["status"] == "neural_fit_complete", "Global model is incomplete")
    t.checkpoint(source / "best.pt")
    dest = run / "joint_global_archive" / ("seed%d" % seed)
    if dest.exists():
        hashes = load(dest / "SHA256.json")
        for name, wanted in hashes.items():
            verified(dest / name, wanted)
            verified(source / name, wanted)
        return
    dest.mkdir(parents=True)
    names = ["best.pt", "best.sha256.json", "initial.pt", "initial.sha256.json", "last.pt", "last.sha256.json",
             "summary.json", "configuration.json", "epochs.jsonl"]
    for name in names:
        shutil.copyfile(source / name, dest / name)
    dump(dest / "SHA256.json", {name: sha(dest / name) for name in names})
    for path in dest.iterdir():
        path.chmod(0o444)
    dest.chmod(0o555)
    print("JOINT_GLOBAL_COPY_PRESERVED", seed, str(dest), flush=True)


def train(stage, run, task):
    import torch
    restart = load(run / "cpu_restart_ready.json")
    require(restart["runner_sha256"] == sha(__file__), "Restart runner changed")
    allocated = int(os.environ["SLURM_CPUS_PER_TASK"])
    threads = min(64, allocated)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    t = import_trainer(run)
    if stage == "report":
        for seed in SEEDS:
            archive_global(t, run, seed)
        t.report(run)
        return
    data = t.Dataset(run)
    if stage == "global":
        require(0 <= task < 3, "Invalid global task")
        seed = SEEDS[task]
        calibrate(t, data, run, seed, allocated)
        progress(t)
        t.fit(run, data, seed, "global")
        archive_global(t, run, seed)
    else:
        require(0 <= task < 30, "Invalid regional task")
        seed, shard = SEEDS[task // 10], task % 10
        settings = load(run / ("global_seed%d/cpu_calibration.json" % seed))
        torch.set_num_threads(min(allocated, settings["selected_threads"]))
        progress(t)
        archive_global(t, run, seed)
        for i, panel in enumerate(data.regional):
            if i % 10 == shard:
                t.fit(run, data, seed, "S1", panel)
                t.fit(run, data, seed, "S3", panel)
        archive_global(t, run, seed)
        print("NEURAL_REGIONAL_TASK_COMPLETE", task, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("handoff", "global", "regional", "report"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--task", type=int, default=0)
    a = p.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")), "Compute allocation required")
    a.root, a.run = a.root.resolve(), a.run.resolve()
    require(a.run.parent == a.root / "results" and a.run.name.startswith("reference_gpt2_cpu64_"), "Invalid output directory")
    print("CPU64_STAGE", a.stage, "HOST", os.environ["SLURMD_NODENAME"], "RUN", str(a.run), flush=True)
    if a.stage == "handoff":
        handoff(a.root, a.run)
    else:
        train(a.stage, a.run, a.task)


if __name__ == "__main__":
    main()
