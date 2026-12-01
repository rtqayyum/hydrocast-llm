"""Checkpoint-preserving CPU DDP continuation for the pinned HydroCast A1 run.

Never edits the old run. A measured speed check must pass before scoped cancellation.
Three seeds x three ranks x 44 allocated CPUs = 396 global-training CPUs.
"""
import argparse
import builtins
import copy
from datetime import timedelta
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import pwd
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

SOURCE_HASHES = {
    "utp_water_model.py": "2cb75d284a2a9b20a579780242e0f2fff5f8f7b7b6a47647c026f3255d265a48",
    "utp_water_training.py": "b6e7b72c3ae2455ba484a93de063db907e8dfc8efc77fd5fa5cdb621d439694b",
}
OLD_JOBS = {"3129358": "hc_gpt2_global", "3129359": "hc_gpt2_regional", "3129360": "hc_gpt2_report"}
SEEDS = [42, 123, 2026]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def emit(event, **fields):
    print(event, json.dumps(fields, allow_nan=False), flush=True)


def base_module(run):
    run = Path(run)
    for name, digest in SOURCE_HASHES.items():
        require(sha(run / name) == digest, "Pinned source changed: " + name)
    ready = load(run / "preparation_complete.json")
    require(sha(run / "dataset.json") == ready["dataset_sha256"], "Dataset manifest changed")
    require(sha(run / "gpt2_model.safetensors") == ready["backbone_sha256"], "Backbone changed")
    for name, digest in ready["source_hashes"].items():
        require(sha(run / name) == digest, "Prepared source changed: " + name)
    sys.path.insert(0, str(run))
    for name in ("utp_water_training", "utp_water_model"):
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).parent.resolve() == run.resolve(), "Conflicting imported source")
    return importlib.import_module("utp_water_training")


def scheduler_jobs():
    user = pwd.getpwuid(os.getuid()).pw_name
    q = subprocess.run(["squeue", "-h", "-r", "-u", user, "-o", "%i|%j|%T"],
                       check=True, capture_output=True, text=True, timeout=60)
    rows = []
    for line in q.stdout.splitlines():
        fields = line.strip().split("|")
        require(len(fields) == 3, "Unexpected scheduler output")
        jid, name, state = fields
        parent = jid.split("_", 1)[0]
        if parent in OLD_JOBS:
            require(name == OLD_JOBS[parent], "Refusing cancellation of a mismatched job")
            if parent != "3129358":
                require(state == "PENDING", "Regional/report work already started; old campaign retained")
            rows.append((parent, jid, name, state))
    return rows


def copy_checked_checkpoint(src, dest):
    """Copy a stable checkpoint and sidecar; never load an unchecked pickle."""
    src, dest = Path(src), Path(dest)
    sidecar = src.with_suffix(".sha256.json")
    expected = load(sidecar)["sha256"]
    shutil.copyfile(src, dest)
    require(sha(dest) == expected, "Checkpoint was being written; retry")
    require(load(sidecar)["sha256"] == expected, "Checkpoint sidecar changed; retry")
    dump(dest.with_suffix(".sha256.json"), {"sha256": expected})
    return torch.load(dest, map_location="cpu", weights_only=True)


def snapshot_seed(old, run, seed):
    src = old / ("global_seed%d" % seed)
    out = run / ("global_seed%d" % seed)
    trial = run / ("snapshot_seed%d.tmp" % seed)
    trial.mkdir(exist_ok=True)
    # A last checkpoint is required; an unfinished first epoch is never discarded.
    last = copy_checked_checkpoint(src / "last.pt", trial / "last.pt")
    best = copy_checked_checkpoint(src / "best.pt", trial / "best.pt")
    initial = copy_checked_checkpoint(src / "initial.pt", trial / "initial.pt")
    expected = {"dataset_sha256": sha(run / "dataset.json"), "policy_sha256": sha(run / "policy.json"),
                "seed": seed, "mode": "global", "panel": None,
                "model_id": load(run / "policy.json")["model"]}
    require(all(s["identity"] == expected for s in (last, best, initial)), "Checkpoint identity differs")
    require(isinstance(last["next_epoch"], int) and 1 <= last["next_epoch"] <= 1000,
            "No completed epoch in the checkpoint")
    require(1 <= best["epoch"] <= last["next_epoch"] and best["validation_mse"] == last["best"],
            "Best/last checkpoints not from a consistent save boundary")
    require(all(k in last for k in ("optimizer", "torch_rng", "bad", "model")), "Incomplete resume state")
    # Preserve the completed history; tolerate an append still in progress.
    records = []
    log = src / "epochs.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["epoch"] <= last["next_epoch"]:
                records.append(row)
    (trial / "epochs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    out.mkdir(exist_ok=True)
    for f in trial.iterdir():
        os.replace(f, out / f.name)
    trial.rmdir()
    result = {"seed": seed, "completed_epoch": last["next_epoch"], "best_epoch": best["epoch"],
              "last_sha256": sha(out / "last.pt"), "best_sha256": sha(out / "best.pt")}
    emit("CHECKPOINT_SNAPSHOT_READY", **result)
    return result


def snapshot(old, run, wait_seconds=12600):
    for command in ("squeue", "scancel"):
        require(shutil.which(command), "Missing scheduler command: " + command)
    scheduler_jobs()
    base_module(old)
    require(not run.exists(), "Output already exists; use its saved job record, do not overwrite")
    run.mkdir(mode=0o700)
    for name in (*SOURCE_HASHES, "dataset.json", "policy.json", "panels.json", "regional_panels.json",
                 "preparation_complete.json", "backbone.json"):
        shutil.copyfile(old / name, run / name)
    for name in ("tiles", "gpt2_model.safetensors"):
        (run / name).symlink_to((old / name).resolve(), target_is_directory=name == "tiles")
    state = {"source_run": str(old), "original_jobs": OLD_JOBS, "snapshots": [],
             "dataset_sha256": sha(run / "dataset.json"), "data_reprepared": False,
             "effective_batch_size": 16, "world_size": 3, "cpus_per_rank": 44,
             "global_cpu_ceiling": 396, "regional_cpu_ceiling": 400,
             "execution_change": "CPU Gloo DDP; origin splitting; summed masked loss / full-batch observed count",
             "bitwise_trajectory_equivalent": False, "test_evaluation": False}
    deadline = time.monotonic() + wait_seconds
    for seed in SEEDS:
        while True:
            try:
                entry = snapshot_seed(old, run, seed)
                state["snapshots"].append(entry)
                break
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                active = scheduler_jobs()
                require(any(x[0] == "3129358" for x in active),
                        "No valid saved epoch and no active global jobs; nothing cancelled: " + str(exc))
                require(time.monotonic() < deadline,
                        "Checkpoint wait expired; original jobs remain untouched: " + str(exc))
                emit("WAITING_FOR_SAVED_EPOCH", seed=seed, reason=str(exc), old_jobs_cancelled=False)
                time.sleep(30)
    state["runtime_sha256"] = sha(Path(__file__))
    dump(run / "migration.json", state)
    emit("DDP_SNAPSHOT_COMPLETE", output=str(run), old_jobs_cancelled=False)


def refresh_and_switch(run):
    require(load(run / "benchmark.json")["switch_recommended"], "No measured throughput improvement")
    state = load(run / "migration.json")
    old = Path(state["source_run"])
    scheduler_jobs()
    fresh = []
    # Refresh snapshots just before cancellation, minimizing replayed work.
    for seed in SEEDS:
        for attempt in range(10):
            try:
                fresh.append(snapshot_seed(old, run, seed))
                break
            except (OSError, KeyError, ValueError, RuntimeError):
                if attempt == 9:
                    raise
                time.sleep(3)
    state["snapshots"] = fresh
    dump(run / "migration.json", state)
    live = scheduler_jobs()
    dump(run / "handoff_intent.json", {"old_jobs": OLD_JOBS, "snapshots": fresh})
    user = pwd.getpwuid(os.getuid()).pw_name
    # Only these exact old campaign IDs; preparation and unrelated jobs are untouched.
    for parent in ("3129360", "3129359", "3129358"):
        if any(row[0] == parent for row in live):
            subprocess.run(["scancel", "--user=" + user, parent], check=True, timeout=60)
            emit("OLD_CAMPAIGN_JOB_CANCEL_REQUESTED", job=parent)
    deadline = time.monotonic() + 600
    while True:
        q = subprocess.run(["squeue", "-h", "-r", "-u", user, "-o", "%i"],
                           check=True, capture_output=True, text=True, timeout=60)
        remain = [s.strip() for s in q.stdout.splitlines() if s.strip().split("_", 1)[0] in OLD_JOBS]
        if not remain:
            break
        require(time.monotonic() < deadline, "Old tasks still present; new fitting not allowed")
        time.sleep(5)
    dump(run / "handoff_complete.json", {"source_run": str(old), "old_jobs_stopped": True,
                                        "snapshots": fresh, "original_files_deleted": False})
    emit("CHECKPOINT_SAFE_HANDOFF_COMPLETE", run=str(run))


def ranks():
    return dist.get_rank(), dist.get_world_size()


def ddp_step(base, data, model, optimizer, key):
    """Preserve one original optimizer step, including unequal masks/partial batches."""
    rank, world = ranks()
    tile, offsets = key
    global_count = int((data.tiles[tile]["roles"][:, offsets] == 1).sum())
    require(global_count > 0, "Empty full training batch")
    subset = offsets[rank::world]
    empty = len(subset) == 0
    actual = offsets[:1] if empty else subset
    x, y, mask, *_ = data.batch((tile, actual), 1)
    optimizer.zero_grad(set_to_none=True)
    pred = model(torch.from_numpy(x))
    if empty:
        loss = pred.sum() * 0.0  # Every rank participates, without duplicating labels.
        sse, count = 0.0, 0
    else:
        m, target = torch.from_numpy(mask), torch.from_numpy(y)
        errors = pred[m] - target[m]
        require(torch.isfinite(errors).all(), "Nonfinite training values")
        square_sum = errors.square().sum()
        loss = square_sum * (world / global_count)  # DDP averages gradients over ranks.
        sse, count = float(square_sum.detach()), int(mask.sum())
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            require(torch.isfinite(parameter.grad).all(), "Nonfinite gradient")
    optimizer.step()
    return sse, count, global_count


def serial_step(base, data, model, optimizer, key):
    x, y, mask, *_ = data.batch(key, 1)
    optimizer.zero_grad(set_to_none=True)
    loss = base.masked_mse(model(torch.from_numpy(x)), torch.from_numpy(y), torch.from_numpy(mask))
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            require(torch.isfinite(p.grad).all(), "Nonfinite benchmark gradient")
    optimizer.step()


def new_benchmark_model(base, state, seed):
    torch.manual_seed(seed)
    model = base.WaterUTP()
    model.stage(False)
    model.load_state_dict(state["model"], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=base.POLICY["learning_rate"])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    model.train()
    return model, optimizer


def benchmark(base, data, run, sample_count=24, repetitions=3):
    rank, world = ranks()
    require(world == 3, "Production speed comparison requires exactly three ranks")
    state = base.checkpoint(run / "global_seed42/last.pt")
    all_batches, _ = data.schedule(1)
    selection = np.random.default_rng(20261201).choice(len(all_batches), min(sample_count, len(all_batches)), replace=False)
    keys = [all_batches[int(i)] for i in selection]
    # A real-model numerical check, with dropout disabled, precedes any timing/cancellation.
    torch.set_num_threads(8)
    check_model, check_opt = new_benchmark_model(base, state, 8100)
    check_model.eval()
    wrapped = DDP(check_model, device_ids=None, broadcast_buffers=False)
    wrapped.eval()
    ddp_step(base, data, wrapped, check_opt, keys[0])
    agree = [True]
    if rank == 0:
        reference, reference_opt = new_benchmark_model(base, state, 8100)
        reference.eval()
        serial_step(base, data, reference, reference_opt, keys[0])
        agree[0] = all(torch.allclose(a, b, rtol=1e-4, atol=2e-6)
                       for a, b in zip(reference.parameters(), check_model.parameters()))
        del reference, reference_opt
    dist.broadcast_object_list(agree, src=0)
    require(agree[0], "Distributed masked-loss/update agreement failed; old jobs untouched")
    del wrapped, check_model, check_opt
    if rank == 0:
        emit("DISTRIBUTED_UPDATE_AGREEMENT_PASS", effective_batch_size=16)
    trials = {"serial_40": []}
    # Current allocation gives 44 CPUs/rank, enough to measure the old 40-thread path fairly.
    for rep in range(repetitions):
        dist.barrier()
        elapsed = [None]
        if rank == 0:
            torch.set_num_threads(40)
            model, optimizer = new_benchmark_model(base, state, 9000 + rep)
            for key in keys[:2]:
                serial_step(base, data, model, optimizer, key)
            begin = time.monotonic()
            for key in keys:
                serial_step(base, data, model, optimizer, key)
            elapsed[0] = time.monotonic() - begin
            del model, optimizer
        dist.broadcast_object_list(elapsed, src=0)
        trials["serial_40"].append(elapsed[0])
    for threads in (8, 16, 32, 44):
        label = "ddp3_%d" % threads
        trials[label] = []
        torch.set_num_threads(threads)
        for rep in range(repetitions):
            model, optimizer = new_benchmark_model(base, state, 9000 + rep)
            model = DDP(model, device_ids=None, broadcast_buffers=False, gradient_as_bucket_view=True)
            for key in keys[:2]:
                ddp_step(base, data, model, optimizer, key)
            dist.barrier()
            begin = time.monotonic()
            for key in keys:
                ddp_step(base, data, model, optimizer, key)
            seconds = torch.tensor(time.monotonic() - begin, dtype=torch.float64)
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            trials[label].append(float(seconds))
            del model, optimizer
        if rank == 0:
            emit("CPU_THROUGHPUT_COMPARISON", configuration=label, seconds=trials[label])
    best = min((k for k in trials if k.startswith("ddp")), key=lambda k: statistics.median(trials[k]))
    old_time, new_time = statistics.median(trials["serial_40"]), statistics.median(trials[best])
    result = {"batch_indices": list(map(int, selection)), "trial_seconds": trials,
              "selected_threads_per_rank": int(best.rsplit("_", 1)[1]), "allocated_cpus_per_rank": 44,
              "world_size": world, "measured_speedup": old_time / new_time,
              "switch_recommended": new_time < 0.95 * old_time,
              "scope": "Training-step sample only; not an end-to-end campaign speed guarantee",
              "saved_checkpoint_weights_updated": False, "validation_used_for_tuning": False,
              "real_model_update_agreement_passed": True}
    if rank == 0:
        dump(run / "benchmark.json", result)
        emit("CPU_BENCHMARK_COMPLETE", **{k: result[k] for k in ("selected_threads_per_rank", "measured_speedup", "switch_recommended")})
    dist.barrier()
    require(result["switch_recommended"], "No demonstrated DDP speedup: original jobs NOT cancelled; replacement chain stops")


def parallel_validation(base, data, model, batches):
    rank, world = ranks()
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for key in batches[rank::world]:
            x, y, mask, *_ = data.batch(key, 2)
            pred = model(torch.from_numpy(x)).numpy()
            require(np.isfinite(pred[mask]).all(), "Nonfinite validation prediction")
            total += float(np.square(pred[mask].astype(np.float64) - y[mask]).sum())
            count += int(mask.sum())
    values = torch.tensor([total, count], dtype=torch.float64)
    dist.all_reduce(values)
    require(values[1] > 0, "No validation cells")
    return float(values[0] / values[1]), int(values[1])


def global_archive(base, run, seed):
    src = run / ("global_seed%d" % seed)
    out = run / "global_before_regional" / ("seed%d" % seed)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("initial.pt", "best.pt", "last.pt"):
        base.checkpoint(src / name)
        for f in (src / name, (src / name).with_suffix(".sha256.json")):
            dest = out / f.name
            if dest.exists():
                require(sha(dest) == sha(f), "Existing global archive differs; never overwrite it")
            else:
                shutil.copyfile(f, dest)
                dest.chmod(0o444)
            files[f.name] = sha(dest)
    archive = {"seed": seed, "files": files, "selected_epoch": load(src / "summary.json")["selected_epoch"],
               "dataset_sha256": sha(run / "dataset.json"), "regional_finetuning_applied": False}
    manifest = out / "archive.json"
    if manifest.exists():
        require(load(manifest) == archive, "Global archive manifest changed")
    else:
        dump(manifest, archive)
        manifest.chmod(0o444)
    emit("GLOBAL_MODEL_COPY_PRESERVED", seed=seed, directory=str(out))


def verify_archive(run, seed):
    folder = run / "global_before_regional" / ("seed%d" % seed)
    a = load(folder / "archive.json")
    for name, digest in a["files"].items():
        require(sha(folder / name) == digest, "Preserved global copy changed")
    require(sha(run / ("global_seed%d" % seed) / "best.pt") == a["files"]["best.pt"], "Global parent changed")


def train_global(base, data, run, seed):
    rank, world = ranks()
    out = run / ("global_seed%d" % seed)
    state = base.checkpoint(out / "last.pt")
    identity = state["identity"]
    require(identity["seed"] == seed and identity["mode"] == "global" and
            identity["dataset_sha256"] == sha(run / "dataset.json") and
            identity["policy_sha256"] == sha(run / "policy.json"), "Wrong resume identity")
    torch.manual_seed(seed)
    raw = base.WaterUTP()
    accounting = raw.stage(False)
    raw.load_state_dict(state["model"], strict=True)
    optimizer = torch.optim.Adam(raw.parameters(), lr=base.POLICY["learning_rate"])
    optimizer.load_state_dict(state["optimizer"])
    model = DDP(raw, device_ids=None, broadcast_buffers=False, gradient_as_bucket_view=True)
    if "rank_rng" in state:
        require(state["ddp_world_size"] == world, "DDP resume world size changed")
        torch.set_rng_state(state["rank_rng"][rank])
    elif rank == 0:
        torch.set_rng_state(state["torch_rng"])
    else:
        torch.manual_seed(seed + 1000003 * rank + state["next_epoch"])
    start, best, bad = state["next_epoch"], state["best"], state["bad"]
    train, cells = data.schedule(1)
    validation, val_cells = data.schedule(2)
    require(cells == data.meta["training_cells"] and val_cells == data.meta["validation_cells"], "Coverage mismatch")
    if rank == 0:
        emit("DDP_GLOBAL_RESUME", seed=seed, next_epoch=start + 1, saved_epoch=start, ranks=world,
             threads_per_rank=torch.get_num_threads(), batches=len(train), training_cells=cells,
             validation_cells=val_cells, maximum_epochs=base.POLICY["maximum_epochs"])
    started = time.monotonic()
    for epoch in range(start, base.POLICY["maximum_epochs"]):
        if bad >= base.POLICY["patience"]:
            break
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        accum = torch.zeros(2, dtype=torch.float64)
        begun = time.monotonic()
        for step, index in enumerate(order, 1):
            sse, count, _ = ddp_step(base, data, model, optimizer, train[int(index)])
            accum += torch.tensor([sse, count], dtype=torch.float64)
            if step % 100 == 0 or step == len(order):
                aggregate = accum.clone()
                dist.all_reduce(aggregate)
                if rank == 0:
                    elapsed = time.monotonic() - begun
                    info = {"seed": seed, "epoch": epoch + 1, "maximum_epochs": base.POLICY["maximum_epochs"],
                            "phase": "training", "batches_done": step, "batches_total": len(order),
                            "batch_pct": 100 * step / len(order), "target_cells_done": int(aggregate[1]),
                            "target_cells_total": cells, "training_mse_so_far": float(aggregate[0] / aggregate[1]),
                            "elapsed_epoch_training_seconds": elapsed,
                            "approx_remaining_training_seconds": elapsed / step * (len(order) - step),
                            "eta_excludes_validation_and_checkpoint": True}
                    dump(out / "progress.json", info)
                    emit("DDP_PROGRESS", **info)
        dist.all_reduce(accum)
        require(int(accum[1]) == cells, "Not every eligible training target was used exactly once")
        if rank == 0:
            dump(out / "progress.json", {"phase": "validation", "seed": seed, "epoch": epoch + 1,
                "training_cells_done": cells, "training_cells_total": cells, "validation_cells_total": val_cells})
            emit("DDP_VALIDATION_START", seed=seed, epoch=epoch + 1, total_cells=val_cells)
        value, nval = parallel_validation(base, data, raw, validation)
        require(nval == val_cells, "Validation coverage changed")
        improved = value < best
        if improved:
            best, bad = value, 0
        else:
            bad += 1
        rngs = [None] * world
        dist.all_gather_object(rngs, torch.get_rng_state())
        if rank == 0:
            if improved:
                base.atomic_checkpoint(out / "best.pt", {"identity": identity, "model": raw.state_dict(),
                    "epoch": epoch + 1, "validation_mse": value})
            base.atomic_checkpoint(out / "last.pt", {"identity": identity, "model": raw.state_dict(),
                "optimizer": optimizer.state_dict(), "next_epoch": epoch + 1, "best": best, "bad": bad,
                "torch_rng": rngs[0], "rank_rng": rngs, "ddp_world_size": world})
            record = {"epoch": epoch + 1, "training_mse": float(accum[0] / accum[1]),
                      "validation_mse": value, "training_cells": cells, "validation_cells": nval,
                      "seconds": time.monotonic() - begun, "ddp_ranks": world, "patience_used": bad}
            with (out / "epochs.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            emit("DDP_EPOCH_COMPLETE", seed=seed, **record)
        dist.barrier()
    selected = base.checkpoint(out / "best.pt")
    raw.load_state_dict(selected["model"], strict=True)
    portion = validation[rank::world]
    if portion:
        _, _, predictions = base.evaluate(raw, data, portion, True)
    else:
        predictions = np.empty(0, dtype=base.PRED)
    np.save(out / ("validation_rank%d.npy" % rank), predictions, allow_pickle=False)
    dist.barrier()
    if rank == 0:
        pred = np.concatenate([np.load(out / ("validation_rank%d.npy" % r), allow_pickle=False) for r in range(world)])
        pred = base.sorted_predictions(pred)
        require(len(pred) == val_cells, "Prediction coverage differs")
        keys = np.array(list(zip(pred["constituent"], pred["station"], pred["target_week"])), dtype=np.int64)
        require(len(np.unique(keys, axis=0)) == len(pred), "Repeated validation targets")
        np.save(out / "validation_predictions.npy", pred, allow_pickle=False)
        base.table(out / "validation_metrics.csv", base.metric_rows(pred, "S2", seed))
        base.dump(out / "summary.json", {"status": "neural_fit_complete", "identity": identity,
            "training_cells_per_epoch": cells, "validation_cells": val_cells,
            "selected_epoch": selected["epoch"], "selected_validation_mse": selected["validation_mse"],
            "training_seconds_this_invocation": time.monotonic() - started, "parameter_accounting": accounting,
            "stopping_reason": "validation_patience" if bad >= base.POLICY["patience"] else "maximum_epochs",
            "llm_trained": True, "regional_finetuning_performed": False, "test_evaluation": False,
            "development_query_scored": False, "exact_reference_replication": False,
            "prediction_sha256": sha(out / "validation_predictions.npy"), "best_checkpoint_sha256": sha(out / "best.pt"),
            "execution": "origin_split_DDP3", "effective_batch_size": 16, "bitwise_old_trajectory_preserved": False})
        global_archive(base, run, seed)
        dump(out / "progress.json", {"phase": "complete", "seed": seed, "selected_epoch": selected["epoch"],
            "training_cells_per_epoch": cells, "validation_cells": val_cells, "global_copy_preserved": True})
        emit("DDP_GLOBAL_COMPLETE", seed=seed)
    dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["snapshot", "benchmark", "switch", "global", "regional", "report"])
    p.add_argument("--run", required=True)
    p.add_argument("--old", default=str(Path.home() / "hpc/hydrocast-llm/results/reference_gpt2_water_3129357"))
    p.add_argument("--task", type=int, default=0)
    a = p.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")), "Compute execution required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run = Path(a.run).resolve()
    if a.stage == "snapshot":
        snapshot(Path(a.old).resolve(), run)
        return
    if a.stage == "switch":
        refresh_and_switch(run)
        return
    require(sha(Path(__file__)) == load(run / "migration.json")["runtime_sha256"], "Continuation runtime changed")
    base = base_module(run)
    if a.stage in ("global", "regional", "report"):
        require(load(run / "handoff_complete.json")["old_jobs_stopped"], "No completed handoff")
    if a.stage in ("benchmark", "global"):
        require(int(os.environ["SLURM_CPUS_PER_TASK"]) >= 44, "44 CPUs/rank required")
        dist.init_process_group("gloo", rank=int(os.environ["SLURM_PROCID"]),
                                world_size=int(os.environ["SLURM_NTASKS"]), timeout=timedelta(minutes=30))
        require(dist.get_world_size() == 3, "Expected three ranks")
        try:
            data = base.Dataset(run)
            if dist.get_rank() == 0:
                emit("DDP_DATA_READY", training_cells=data.meta["training_cells"],
                     validation_cells=data.meta["validation_cells"], tiles=len(data.tiles))
            if a.stage == "benchmark":
                benchmark(base, data, run)
            else:
                require(0 <= a.task < 3, "Invalid seed task")
                torch.set_num_threads(load(run / "benchmark.json")["selected_threads_per_rank"])
                train_global(base, data, run, SEEDS[a.task])
        finally:
            dist.destroy_process_group()
    elif a.stage == "regional":
        require(0 <= a.task < 30, "Invalid regional task")
        seed, shard = SEEDS[a.task // 10], a.task % 10
        torch.set_num_threads(min(40, int(os.environ["SLURM_CPUS_PER_TASK"])))
        verify_archive(run, seed)
        data = base.Dataset(run)
        clock = {"start": time.monotonic(), "epoch": None}
        def logged_print(*values, **kwargs):
            builtins.print(*values, **kwargs)
            if values and values[0] == "NEURAL_TRAINING_START":
                clock.update(start=time.monotonic(), epoch=None)
            elif values and values[0] == "NEURAL_PROGRESS":
                epoch, step, total = int(values[5]), int(values[7]), int(values[9])
                if clock["epoch"] not in (None, epoch):
                    clock["start"] = time.monotonic()
                clock["epoch"] = epoch
                elapsed = time.monotonic() - clock["start"]
                emit("REGIONAL_PROGRESS", seed=seed, arm=values[2], panel=values[3], epoch=epoch,
                     batches_done=step, batches_total=total, batch_pct=100*step/total,
                     approximate_training_seconds_remaining=elapsed/step*(total-step))
            elif values and values[0] == "NEURAL_EPOCH_COMPLETE":
                clock.update(start=time.monotonic(), epoch=None)
        base.print = logged_print
        for i, panel in enumerate(data.regional):
            if i % 10 == shard:
                base.fit(run, data, seed, "S1", panel)
                base.fit(run, data, seed, "S3", panel)
        verify_archive(run, seed)
        emit("REGIONAL_SHARD_COMPLETE", task=a.task)
    else:
        torch.set_num_threads(min(4, int(os.environ["SLURM_CPUS_PER_TASK"])))
        for seed in SEEDS:
            verify_archive(run, seed)
        base.report(run)


if __name__ == "__main__":
    main()
