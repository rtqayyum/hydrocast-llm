"""Independent one-GPU continuation of HydroCast A1; never controls CPU jobs.

Uses the unchanged numerical model and dataset reader from the pinned CPU run.
Physical copies, explicit checkpoint identity migration, FP32 CUDA execution,
masked gradient accumulation, resumable batches, and immutable global archives.
"""
import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import sys
import time
import hashlib

import numpy as np
import torch

SEEDS = [42, 123, 2026]
SOURCES = {
    "utp_water_model.py": "2cb75d284a2a9b20a579780242e0f2fff5f8f7b7b6a47647c026f3255d265a48",
    "utp_water_training.py": "b6e7b72c3ae2455ba484a93de063db907e8dfc8efc77fd5fa5cdb621d439694b",
}
STOP = False


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def emit(event, **fields):
    print(event, json.dumps(fields, allow_nan=False), flush=True)


def verified_copy(src, dst, expected=None):
    """Independent bytes, not a symbolic link or hardlink; refuse changed inputs."""
    src, dst = Path(src), Path(dst)
    expected = expected or sha(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    require(not dst.exists(), "Refusing overwrite: " + str(dst))
    shutil.copyfile(src, dst)
    require(not dst.is_symlink() and not os.path.samefile(src, dst), "Copy is not independent")
    require(sha(dst) == expected and sha(src) == expected, "Source changed while copying: " + str(src))
    return expected


def copy_tree(src, dst):
    """Follow file links into physical copies; refuse directory links/cycles."""
    result = {}
    for folder, dirs, files in os.walk(src, followlinks=False):
        require(not any((Path(folder)/d).is_symlink() for d in dirs), "Unexpected directory symlink")
        for name in sorted(files):
            source = Path(folder)/name
            relative = source.relative_to(src)
            result[str(relative)] = verified_copy(source, Path(dst)/relative)
    return result


def checked_checkpoint(path):
    path = Path(path)
    digest = load(path.with_suffix(".sha256.json"))["sha256"]
    require(sha(path) == digest, "Checkpoint checksum mismatch: " + str(path))
    return torch.load(path, map_location="cpu", weights_only=True)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def save_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(cpu_tree(state), tmp)
    os.replace(tmp, path)
    dump(path.with_suffix(".sha256.json"), {"sha256": sha(path)})


def stable_seed(source, dest, seed, dataset_hash, policy_hash, model_id):
    """Read only stable, coherent initial/best/last sets at a completed epoch."""
    src = Path(source)/("global_seed%d" % seed)
    dest.mkdir(parents=True)
    states = {}
    for name in ("last.pt", "best.pt", "initial.pt"):
        side = src/name
        digest = load(side.with_suffix(".sha256.json"))["sha256"]
        verified_copy(side, dest/name, digest)
        require(load(side.with_suffix(".sha256.json"))["sha256"] == digest, "Checkpoint save in progress")
        dump((dest/name).with_suffix(".sha256.json"), {"sha256": digest})
        states[name] = checked_checkpoint(dest/name)
    identity = dict(dataset_sha256=dataset_hash, policy_sha256=policy_hash,
                    seed=seed, mode="global", panel=None, model_id=model_id)
    require(all(s["identity"] == identity for s in states.values()), "Wrong checkpoint lineage")
    last, best = states["last.pt"], states["best.pt"]
    require(1 <= last["next_epoch"] <= 1000 and 1 <= best["epoch"] <= last["next_epoch"], "Invalid checkpoint epochs")
    require(best["validation_mse"] == last["best"], "Incoherent best/last pair")
    require(all(k in last for k in ("model", "optimizer", "bad", "torch_rng")), "Missing optimizer/RNG state")
    history = src/"epochs.jsonl"
    records = []
    if history.exists():
        for text in history.read_text().splitlines():
            try:
                row = json.loads(text)
                if row["epoch"] <= last["next_epoch"]:
                    records.append(row)
            except (ValueError, KeyError):
                continue
    (dest/"epochs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    return {"source": str(source), "seed": seed, "completed_epoch": last["next_epoch"],
            "best_epoch": best["epoch"], "last_sha256": sha(dest/"last.pt")}


def snapshot(root, run):
    """Copy only the full campaign dependency set, not unrelated raw archives."""
    root, run = Path(root).resolve(), Path(run).resolve()
    old = root/"results/reference_gpt2_water_3129357"
    require(not (run/"gpu_copy_complete.json").exists(), "GPU workspace is already prepared")
    require(not run.is_relative_to(root), "GPU workspace must be outside the CPU project")
    original = load(old/"dataset.json")
    ready = load(old/"preparation_complete.json")
    require(sha(old/"dataset.json") == ready["dataset_sha256"], "CPU dataset manifest changed")
    for name, digest in SOURCES.items():
        require(sha(old/name) == digest, "Pinned CPU source differs")
    require(sha(old/"gpt2_model.safetensors") == ready["backbone_sha256"], "Backbone changed")
    run.mkdir(parents=True, exist_ok=True)
    baseline_source = Path(original["baseline"])
    contract_source = Path(original["contract"])
    required_bytes = sum((old/row["file"]).stat().st_size for row in original["tiles"])
    for source_dir in (baseline_source/"models", baseline_source/"report", contract_source):
        required_bytes += sum(p.stat().st_size for p in source_dir.rglob("*") if p.is_file())
    required_bytes += (old/"gpt2_model.safetensors").stat().st_size + 20*1024**3
    require(shutil.disk_usage(run).free > required_bytes, "Insufficient space for independent GPU workspace")
    emit("GPU_COPY_PLAN", required_free_bytes=required_bytes, raw_archives_included=False)
    lineage = run/"lineage"
    lineage.mkdir(exist_ok=True)
    copied = {}
    for name in (*SOURCES, "policy.json", "panels.json", "regional_panels.json", "backbone.json", "gpt2_model.safetensors"):
        copied[name] = verified_copy(old/name, run/name)
    for name in ("dataset.json", "preparation_complete.json"):
        verified_copy(old/name, lineage/("source_"+name))
    for i, info in enumerate(original["tiles"], 1):
        relative = Path(info["file"])
        require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe tile path")
        copied[str(relative)] = verified_copy(old/relative, run/relative, info["sha256"])
        if i % 25 == 0 or i == len(original["tiles"]):
            emit("GPU_DATA_COPY_PROGRESS", tiles_done=i, tiles_total=len(original["tiles"]))
    # Matched reporting is independent of the CPU experiment folders as well.
    baseline = Path(original["baseline"])
    require(sha(baseline/"report/summary.json") == original["baseline_summary_sha256"], "Baseline changed")
    for name in ("report", "models"):
        for relative, digest in copy_tree(baseline/name, run/"baseline_copy"/name).items():
            copied[str(Path("baseline_copy")/name/relative)] = digest
    contract = Path(original["contract"])
    require(sha(contract/"summary.json") == original["contract_summary_sha256"], "Contract changed")
    for relative, digest in copy_tree(contract, run/"contract_copy").items():
        copied[str(Path("contract_copy")/relative)] = digest
    new = copy.deepcopy(original)
    new["baseline"], new["contract"] = str(run/"baseline_copy"), str(run/"contract_copy")
    dump(run/"dataset.json", new)
    ready = copy.deepcopy(ready)
    ready["dataset_sha256"] = sha(run/"dataset.json")
    dump(run/"preparation_complete.json", ready)
    # Both candidates are this exact known campaign, not an unrestricted search.
    candidates = [old, root/"results/reference_gpt2_cpu396_3129735"]
    imported = []
    for seed in SEEDS:
        successes = []
        for j, source in enumerate(candidates):
            if not (source/("global_seed%d" % seed)/"last.pt").exists():
                continue
            for attempt in range(4):
                trial = run/("copy_trial_%d_%d_%d" % (seed, j, attempt))
                try:
                    result = stable_seed(source, trial, seed, sha(old/"dataset.json"), sha(old/"policy.json"), new["model"])
                    successes.append((result, trial))
                    break
                except (OSError, RuntimeError, KeyError, ValueError) as exc:
                    emit("GPU_SNAPSHOT_RETRY", seed=seed, source=str(source), reason=str(exc))
                    if trial.exists():
                        shutil.rmtree(trial)  # Only a new, failed GPU-copy staging directory.
                    time.sleep(2)
        require(successes, "No coherent completed CPU epoch copied; CPU jobs untouched")
        result, selected = max(successes, key=lambda p: p[0]["completed_epoch"])
        dest = run/"cpu_imports"/("seed%d" % seed)
        dest.parent.mkdir(exist_ok=True)
        os.replace(selected, dest)
        for _, trial in successes:
            if trial.exists():
                shutil.rmtree(trial)
        out = run/("global_seed%d" % seed)
        out.mkdir()
        for name in ("initial.pt", "best.pt", "last.pt"):
            state = checked_checkpoint(dest/name)
            state["identity"]["dataset_sha256"] = sha(run/"dataset.json")
            # Preserve original CPU/DDP state in cpu_imports; GPU gets a recorded new stream.
            state.pop("rank_rng", None)
            state.pop("ddp_world_size", None)
            save_checkpoint(out/name, state)
        shutil.copyfile(dest/"epochs.jsonl", out/"epochs.jsonl")
        for file in dest.iterdir():
            file.chmod(0o444)
        imported.append(result)
        emit("GPU_CHECKPOINT_IMPORTED", **result)
    for path in (run/"tiles").iterdir():
        path.chmod(0o444)
    dump(run/"gpu_copy_complete.json", {
        "status": "independent_gpu_copy_complete", "source_run": str(old),
        "source_dataset_sha256": sha(old/"dataset.json"), "dataset_sha256": sha(run/"dataset.json"),
        "manifest_change": "baseline/contract paths relocated; target arrays and policy unchanged",
        "training_cells": new["training_cells"], "validation_cells": new["validation_cells"],
        "files": copied, "imported_checkpoints": imported,
        "physical_copies": True, "cpu_jobs_cancelled": False, "raw_archives_copied": False,
        "test_evaluation": False, "runtime_sha256": sha(__file__),
    })
    emit("GPU_WORKSPACE_COPY_COMPLETE", run=str(run), training_cells=new["training_cells"], validation_cells=new["validation_cells"])


def base_module(run):
    manifest = load(run/"gpu_copy_complete.json")
    require(sha(__file__) == manifest["runtime_sha256"], "GPU runtime changed")
    require(sha(run/"dataset.json") == manifest["dataset_sha256"], "GPU manifest changed")
    for name, digest in SOURCES.items():
        require(sha(run/name) == digest, "Copied source changed")
    require(sha(run/"gpt2_model.safetensors") == manifest["files"]["gpt2_model.safetensors"], "Backbone changed")
    sys.path.insert(0, str(run))
    return importlib.import_module("utp_water_training")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def step(model, optimizer, x, y, mask, device, microbatch):
    """One original optimizer update, even when split to fit GPU memory."""
    count = int(mask.sum())
    require(count > 0, "Empty supervised batch")
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for first in range(0, len(x), microbatch):
        stop = first + microbatch
        xx = torch.from_numpy(x[first:stop]).to(device)
        yy = torch.from_numpy(y[first:stop]).to(device)
        mm = torch.from_numpy(mask[first:stop]).to(device)
        prediction = model(xx)
        errors = prediction[mm] - yy[mm]
        sse = errors.square().sum()
        (sse / count).backward()
        total += sse.detach()
    finite = torch.isfinite(total)
    for p in model.parameters():
        if p.grad is not None:
            finite = finite & torch.isfinite(p.grad).all()
    require(bool(finite), "Nonfinite loss/gradient; optimizer not updated")
    optimizer.step()
    return float(total), count


def train_step(model, optimizer, batch, device, microbatch):
    # Fail on OOM rather than silently changing the experiment after an optimizer update.
    sse, count = step(model, optimizer, *batch[:3], device, microbatch)
    return sse, count, microbatch


def evaluate(base, data, model, batches, device, microbatch, output=None, progress=None):
    model.eval()
    total, count, records = 0.0, 0, []
    started = time.monotonic()
    with torch.no_grad():
        for i, key in enumerate(batches, 1):
            x, y, mask, raw, physical, weeks = data.batch(key, 2)
            values = []
            for first in range(0, len(x), microbatch):
                values.append(model(torch.from_numpy(x[first:first+microbatch]).to(device)).detach().cpu().numpy())
            pred = np.concatenate(values)
            require(np.isfinite(pred[mask]).all(), "Nonfinite GPU validation prediction")
            total += float(np.square(pred[mask].astype(np.float64)-y[mask]).sum())
            count += int(mask.sum())
            if output is not None:
                tile, _ = key
                z, info = data.tiles[tile], data.info[tile]
                b, n = np.where(mask)
                newest = np.max(np.where(np.isfinite(raw), np.arange(12)[None,None,:], -1), axis=-1)
                require(np.all(newest[mask] >= 0), "Missing persistence context")
                a = np.empty(len(b), dtype=base.PRED)
                a["constituent"], a["panel"], a["tile"] = base.CORE.index(info["constituent"]), info["panel"], tile
                a["station"], a["target_week"] = z["stations"][n], weeks[b]
                a["y"] = physical[b,n]
                a["prediction"] = pred[b,n].astype(np.float64)*float(z["scale"])+float(z["minimum"])
                a["persistence"] = raw[b,n,newest[b,n]]
                records.append(a)
            if progress is not None and (i % 100 == 0 or i == len(batches)):
                dump(progress, dict(phase="validation", batches_done=i, batches_total=len(batches),
                                    target_cells_done=count, elapsed_seconds=time.monotonic()-started))
    require(count > 0, "No validation targets")
    if output is not None:
        pred = base.sorted_predictions(np.concatenate(records))
        keys = np.array(list(zip(pred["constituent"], pred["station"], pred["target_week"])))
        require(len(np.unique(keys, axis=0)) == len(pred), "Duplicate validation target")
        np.save(output, pred, allow_pickle=False)
    return total/count, count


def archive_global(run, seed):
    src = run/("global_seed%d" % seed)
    out = run/"global_before_regional"/("seed%d" % seed)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("initial.pt", "best.pt", "last.pt"):
        checked_checkpoint(src/name)
        for source in (src/name, (src/name).with_suffix(".sha256.json")):
            dest = out/source.name
            if dest.exists():
                require(sha(dest) == sha(source), "Preserved global copy differs; will not overwrite")
            else:
                verified_copy(source, dest)
                dest.chmod(0o444)
            files[dest.name] = sha(dest)
    manifest = {"seed": seed, "files": files, "regional_finetuning_applied": False}
    if (out/"archive.json").exists():
        require(load(out/"archive.json") == manifest, "Archive manifest changed")
    else:
        dump(out/"archive.json", manifest)
        (out/"archive.json").chmod(0o444)
    emit("GPU_GLOBAL_COPY_PRESERVED", seed=seed, path=str(out))


def verify_archive(run, seed):
    folder = run/"global_before_regional"/("seed%d" % seed)
    for name, digest in load(folder/"archive.json")["files"].items():
        require(sha(folder/name) == digest, "Global archive changed")
        require(sha(run/("global_seed%d" % seed)/name) == digest, "Working global parent changed")


def replay_check(base, model, data, key, device):
    x = data.batch(key, 1)[0][:1]
    reference = base.WaterUTP()
    reference.load_state_dict(cpu_tree(model.state_dict()), strict=True)
    reference.eval(); model.eval()
    with torch.no_grad():
        a = reference(torch.from_numpy(x))
        b = model(torch.from_numpy(x).to(device)).detach().cpu()
    torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
    emit("GPU_CPU_REPLAY_PASS", maximum_normalized_delta=float((a-b).abs().max()),
         scope="one training-history input; tolerance rtol=1e-3 atol=1e-4; not bitwise identity")


def fit(base, data, run, seed, mode, device, panel=None):
    require(mode in ("global", "S1", "S3"), "Unknown training mode")
    gid = run/("global_seed%d" % seed)
    pid = None if panel is None else load(run/"panels.json").index(panel)
    out = gid if mode == "global" else run/"regional"/("seed%d_panel%04d_%s" % (seed, pid, mode))
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(dataset_sha256=sha(run/"dataset.json"), policy_sha256=sha(run/"policy.json"),
                    seed=seed, mode=mode, panel=panel, model_id=base.MODEL_ID)
    if mode != "global":
        verify_archive(run, seed)
        source = gid/("best.pt" if mode == "S1" else "initial.pt")
        identity["parent_checkpoint_sha256"] = sha(source)
    if (out/"summary.json").exists():
        s = load(out/"summary.json")
        require(s["identity"] == identity and s["status"] == "neural_fit_complete", "Existing arm differs")
        require(sha(out/"validation_predictions.npy") == s["prediction_sha256"], "Saved predictions changed")
        checked_checkpoint(out/"best.pt")
        if mode == "global":
            archive_global(run, seed)
        return
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = base.WaterUTP().to(device)
    accounting = model.stage(mode == "S1")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=base.POLICY["learning_rate"])
    resume = out/"resume.pt"
    if resume.exists():
        state = checked_checkpoint(resume)
    elif (out/"last.pt").exists():
        state = checked_checkpoint(out/"last.pt")
    else:
        parent = checked_checkpoint(source)
        state = dict(identity=identity, model=parent["model"], next_epoch=0, best=float("inf"), bad=0)
    require(state["identity"] == identity, "Checkpoint identity mismatch")
    model.load_state_dict(state["model"], strict=True)
    if "optimizer" in state:
        opt.load_state_dict(state["optimizer"])
    # PyTorch maps Adam moments to each parameter's device; scalar steps may stay on CPU.
    for p, values in opt.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            if key in values:
                require(values[key].device == p.device, "Adam moment not on parameter device")
    role = "adaptation" if mode == "S1" else 1
    train, cells = data.schedule(role, panel)
    val, vcells = data.schedule(2, panel)
    require(cells > 0 and vcells > 0, "Empty fitting arm")
    if mode == "global":
        require(cells == data.meta["training_cells"] and vcells == data.meta["validation_cells"], "Incomplete global coverage")
    replay_check(base, model, data, train[0], device)
    if "torch_rng" in state:
        torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda":
        if "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        else:
            torch.cuda.manual_seed(seed + 1000003 + int(state["next_epoch"]))
    frozen = {n: p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    start, best, bad = state["next_epoch"], state["best"], state["bad"]
    best_name = state.get("best_checkpoint", "best.pt")
    require(best_name in ("best.pt", "selection_a.pt", "selection_b.pt"), "Unsafe selected-checkpoint path")
    # Four origins per microbatch bounds activation memory; full effective batch remains 16.
    micro = int(state.get("gpu_microbatch", 4))
    elapsed = time.monotonic()
    emit("GPU_TRAINING_START", seed=seed, mode=mode, panel=panel, resumed_completed_epochs=start,
         training_cells=cells, validation_cells=vcells, batches=len(train), maximum_epochs=base.POLICY["maximum_epochs"])
    for epoch in range(start, base.POLICY["maximum_epochs"]):
        if bad >= base.POLICY["patience"]:
            break
        model.train()
        order = np.random.default_rng(seed+epoch).permutation(len(train))
        begin_batch = int(state.get("next_batch",0)) if epoch == start else 0
        seen = int(state.get("seen",0)) if epoch == start else 0
        loss_sum = float(state.get("loss_sum",0.0)) if epoch == start else 0.0
        begun = time.monotonic()
        for pos in range(begin_batch, len(order)):
            batch = data.batch(train[int(order[pos])], role)
            sse, count, micro = train_step(model, opt, batch, device, micro)
            loss_sum += sse; seen += count
            step_number = pos+1
            if step_number % 100 == 0 or step_number == len(order):
                sync(device)
                seconds = time.monotonic()-begun
                info = dict(phase="training", seed=seed, mode=mode, panel=panel, epoch=epoch+1,
                    maximum_epochs=base.POLICY["maximum_epochs"], batches_done=step_number, batches_total=len(order),
                    target_cells_done=seen, target_cells_total=cells, batch_pct=100*step_number/len(order),
                    training_mse_so_far=loss_sum/seen, elapsed_this_epoch_segment_seconds=seconds,
                    approximate_remaining_training_seconds=seconds/(step_number-begin_batch)*(len(order)-step_number),
                    eta_excludes_validation_and_checkpoint=True, gpu_microbatch=micro)
                dump(out/"progress.json", info); dump(run/"progress.json", info)
                emit("GPU_PROGRESS", **info)
            if step_number % 1000 == 0 or STOP:
                saved = dict(identity=identity, model=model.state_dict(), optimizer=opt.state_dict(),
                    next_epoch=epoch, next_batch=step_number, seen=seen, loss_sum=loss_sum,
                    best=best, bad=bad, torch_rng=torch.get_rng_state(), gpu_microbatch=micro, best_checkpoint=best_name)
                if device.type == "cuda":
                    saved["cuda_rng"] = torch.cuda.get_rng_state(device)
                save_checkpoint(resume, saved)
                if STOP:
                    emit("GPU_PAUSED_CHECKPOINT_SAVED", seed=seed, mode=mode, epoch=epoch+1, next_batch=step_number)
                    raise SystemExit(75)
        require(seen == cells, "Every eligible target must be used once in each full epoch")
        dump(run/"progress.json", dict(phase="validation", seed=seed, mode=mode, panel=panel, epoch=epoch+1,
            training_cells_done=seen, validation_cells_total=vcells))
        value, nval = evaluate(base, data, model, val, device, micro, progress=out/"validation_progress.json")
        require(nval == vcells, "Incomplete validation")
        if value < best:
            best, bad = value, 0
            # Alternate slots: do not overwrite the best checkpoint referenced by an
            # older resume.pt until a newer resume state is committed.
            best_name = "selection_b.pt" if best_name == "selection_a.pt" else "selection_a.pt"
            save_checkpoint(out/best_name, dict(identity=identity,model=model.state_dict(),epoch=epoch+1,validation_mse=value))
        else:
            bad += 1
        require(all(torch.equal(dict(model.named_parameters())[n], v) for n,v in frozen.items()), "Frozen attention changed")
        saved = dict(identity=identity, model=model.state_dict(), optimizer=opt.state_dict(), next_epoch=epoch+1,
            best=best, bad=bad, torch_rng=torch.get_rng_state(), gpu_microbatch=micro, best_checkpoint=best_name)
        if device.type == "cuda":
            saved["cuda_rng"] = torch.cuda.get_rng_state(device)
        save_checkpoint(out/"last.pt", saved)
        # resume.pt is the authoritative exact next operation on restarts.
        save_checkpoint(resume, saved)
        record = dict(epoch=epoch+1, training_mse=loss_sum/seen, validation_mse=value,
                      training_cells=seen, validation_cells=nval, seconds=time.monotonic()-begun,
                      execution="single_cuda_FP32", patience_used=bad)
        with (out/"epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        emit("GPU_EPOCH_COMPLETE", seed=seed, mode=mode, panel=panel, **record)
        state = {}
    selected = checked_checkpoint(out/best_name)
    if best_name != "best.pt":
        save_checkpoint(out/"best.pt", selected)
    # The exported completed-global checkpoint set is self-contained.
    final_state = checked_checkpoint(out/"last.pt")
    final_state["best_checkpoint"] = "best.pt"
    save_checkpoint(out/"last.pt", final_state)
    model.load_state_dict(selected["model"], strict=True)
    value, nval = evaluate(base, data, model, val, device, micro, output=out/"validation_predictions.npy")
    require(nval == vcells, "Prediction count mismatch")
    predictions = np.load(out/"validation_predictions.npy",allow_pickle=False)
    base.table(out/"validation_metrics.csv",base.metric_rows(predictions,"S2" if mode=="global" else mode,seed))
    dump(out/"summary.json", dict(status="neural_fit_complete",identity=identity,
        training_cells_per_epoch=cells,validation_cells=vcells,selected_epoch=selected["epoch"],
        selected_validation_mse=selected["validation_mse"],cuda_replayed_validation_mse=value,
        parameter_accounting=accounting,training_seconds_this_invocation=time.monotonic()-elapsed,
        stopping_reason="validation_patience" if bad>=base.POLICY["patience"] else "maximum_epochs",
        llm_trained=True,regional_finetuning_performed=mode=="S1",test_evaluation=False,
        development_query_scored=False,exact_reference_replication=False,execution="single_cuda_FP32",
        prediction_sha256=sha(out/"validation_predictions.npy"),best_checkpoint_sha256=sha(out/"best.pt")))
    if mode=="global":
        archive_global(run,seed)
    else:
        verify_archive(run,seed)
    emit("GPU_FIT_COMPLETE",seed=seed,mode=mode,panel=panel)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["snapshot","global","regional","report"])
    parser.add_argument("--run",required=True)
    parser.add_argument("--root",default=str(Path.home()/"hpc/hydrocast-llm"))
    parser.add_argument("--task",type=int,default=0)
    args=parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID","").isdigit() and os.environ.get("SLURMD_NODENAME","")
        and not os.environ["SLURMD_NODENAME"].lower().startswith(("login","logon")),"Compute allocation required")
    run=Path(args.run).resolve()
    torch.set_num_threads(min(4,int(os.environ.get("SLURM_CPUS_PER_TASK","1"))))
    torch.set_num_interop_threads(1)
    if args.stage=="snapshot":
        snapshot(Path(args.root),run); return
    base=base_module(run)
    if args.stage=="report":
        for seed in SEEDS: verify_archive(run,seed)
        base.report(run)
        emit("GPU_CAMPAIGN_COMPLETE",run=str(run),cpu_jobs_modified=False); return
    require(torch.cuda.is_available() and torch.version.cuda is not None,"CUDA unavailable; refusing CPU fallback")
    require(torch.cuda.device_count()==1,"Exactly one Slurm-visible GPU required")
    device=torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    hardware=dict(host=socket.gethostname(),job=os.environ["SLURM_JOB_ID"],torch=torch.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),
        allocated_cpus=int(os.environ.get("SLURM_CPUS_PER_TASK","1")),gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        precision="float32_no_AMP_no_TF32",cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    emit("GPU_HARDWARE",**hardware)
    dump(run/("hardware_%s_%d.json"%(args.stage,args.task)),hardware)
    def stop(signum,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGUSR1,stop)
    data=base.Dataset(run)
    emit("GPU_DATA_READY",training_cells=data.meta["training_cells"],validation_cells=data.meta["validation_cells"],tiles=len(data.tiles))
    if args.stage=="global":
        require(0<=args.task<3,"Invalid seed task")
        fit(base,data,run,SEEDS[args.task],"global",device)
    else:
        require(0<=args.task<30,"Invalid regional task")
        seed,shard=SEEDS[args.task//10],args.task%10
        for i,panel in enumerate(data.regional):
            if i%10==shard:
                fit(base,data,run,seed,"S1",device,panel)
                fit(base,data,run,seed,"S3",device,panel)
        emit("GPU_REGIONAL_SHARD_COMPLETE",task=args.task)


if __name__=="__main__":
    main()
