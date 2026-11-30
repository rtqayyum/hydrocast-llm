"""Full A1 development-only GPT-2 global/regional training; no protected test scoring.

Consumes the completed contract and immutable weekly ledger. See model module
and docs for explicit departures from an exact traffic-paper reproduction.
"""
import argparse
from collections import defaultdict
import csv
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import urllib.request

import numpy as np
import torch
from utp_water_model import WaterUTP, haar_trend, masked_mse, GPT_REPOSITORY, GPT_REVISION, GPT_SHA256, MODEL_ID

CORE = ["TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN"]
SEEDS = [42, 123, 2026]
ANCHOR = 3658  # (1980-01-07 - 1970-01-01).days
POLICY = {"model": MODEL_ID, "batch_size": 16, "optimizer": "Adam", "learning_rate": 1e-4,
          "maximum_epochs": 1000, "patience": 100, "seed_values": SEEDS,
          "early_stopping": "observed-cell-weighted normalized validation MSE",
          "loss": "masked_MSE", "global_training": "all_A1_training_cells_each_epoch",
          "adaptation": "A1_2010_2014_subset_no_transform_refitting",
          "s3": "same_pretrained_initial_state_regional_only_all_A1_training",
          "trend": "per_window_Haar_level1_MAD_universal_soft_threshold",
          "author_wavelet_settings_verified": False, "exact_reference_replication": False,
          "feature_softmax_axis": "hidden_feature_not_batch", "conv_channels": 64,
          "gru_axis": "station_order_as_public_code", "active_GPT_blocks": 2,
          "embedding_width": 768, "attention_heads": 12,
          "global_freeze": "none", "regional_freeze": "attention_qkv_and_output_projections",
          "drop_last": False, "development_query_scored": False, "test_evaluation": False,
          "source_permissions_approved": False, "formal_gate_approval": False}
WEEKLY = np.dtype([("station", "<i4"), ("week", "<i4"), ("value", "<f8"),
    ("observed_days", "u1"), ("last_observed_day", "<i4"), ("all_days_available_at", "<i4")])
CANDIDATE = np.dtype([("station", "<i4"), ("target_week", "<i4"), ("origin_day", "<i4"),
    ("observed_history_bins", "u1"), ("newest_observation_age_days", "<i4")])
ASSIGNMENT = np.dtype([("role", "u1"), ("adaptation", "?"), ("tile", "<i4")])
PRED = np.dtype([("constituent", "u1"), ("panel", "<i4"), ("tile", "<i4"),
    ("station", "<i4"), ("target_week", "<i4"), ("y", "<f8"), ("prediction", "<f8"), ("persistence", "<f8")])


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(path, values):
    require(bool(values), "Empty results table")
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader(); w.writerows(values)


def checked(path, expected):
    require(Path(path).is_file() and sha(path) == expected, "Input changed: " + str(path))
    return Path(path)


def boolean(s):
    require(s in ("True", "False"), "Invalid CSV boolean")
    return s == "True"


def prepare(run, baseline):
    """Reshape selected weekly arrays once; do not refit splits or normalization."""
    run, baseline = Path(run), Path(baseline)
    require(not (run / "dataset.json").exists(), "Dataset already prepared")
    b = load(baseline / "report/summary.json")
    require(b["status"] == "full_training_baseline_campaign_complete" and not b["test_evaluation"], "Baseline incomplete")
    prep = load(baseline / "preparation_complete.json")
    contract = Path(prep["contract"])
    for path, expected in prep["inputs"].items():
        checked(path, expected)
    c = load(contract / "summary.json")
    require(c["amendment"] == "A1_MAINBASIN_FIXED_CALENDAR" and c["explicit_fold4_reserved"]
            and c["reserved_nodes_excluded_from_context"], "Unexpected A1 contract")
    for name in ("model_nodes.csv", "tiles.csv", "transforms.json", "station_exclusion_groups.csv", "region_training_support.csv"):
        checked(contract / name, c["output_hashes"][name])
    index = Path(c["panel_index"])
    ix = load(index / "summary.json")
    for name in ("node_index.csv", "source_arrays.json"):
        checked(index / name, ix["output_hashes"][name])
    all_nodes, nodes = rows(index / "node_index.csv"), rows(contract / "model_nodes.csv")
    scalers = load(contract / "transforms.json")
    panels = sorted(scalers)
    panel_ids = {p: i for i, p in enumerate(panels)}
    reservations = {int(r["station_index"]): boolean(r["reserved"]) for r in rows(contract / "station_exclusion_groups.csv")}
    bytile = defaultdict(list)
    for node in nodes:
        source = all_nodes[int(node["node_index_row"])]
        require(source["station_id"] == node["station_id"] and source["constituent"] == node["constituent"], "Node identity changed")
        require(not reservations[int(node["station_index"])], "Protected context node")
        bytile[int(node["tile"])].append((node, source))
    sources = load(index / "source_arrays.json")
    # Memory maps are read-only. Every referenced file is checked once, not per epoch.
    arrays = {}
    used_parts = {s["partition"] for group in bytile.values() for _, s in group}
    for part in sorted(used_parts, key=int):
        aa = []
        for name, dtype in (("weekly_observed.npy", WEEKLY), ("candidate_windows.npy", CANDIDATE)):
            info = sources[part][name]
            a = np.load(checked(info["path"], info["sha256"]), mmap_mode="r", allow_pickle=False)
            require(a.ndim == 1 and a.dtype == dtype and len(a) == info["rows"], "Array schema changed")
            aa.append(a)
        name = "roles/%03d.npy" % int(part)
        roles = np.load(checked(contract / name, c["output_hashes"][name]), mmap_mode="r", allow_pickle=False)
        require(roles.dtype == ASSIGNMENT and len(roles) == len(aa[1]), "Misaligned roles")
        arrays[part] = (*aa, roles)
    folder = run / "tiles"
    folder.mkdir()
    counts = np.zeros((10, 3), dtype=np.int64)
    catalog = []
    validation_end = int(c["calendar"]["validation_labels_available_by"])
    for tile, group in sorted(bytile.items()):
        group.sort(key=lambda z: int(z[0]["node_position"]))
        require([int(a["node_position"]) for a, _ in group] == list(range(len(group))), "Node order changed")
        require(1 <= len(group) <= 256, "Unexpected tile size")
        selected = []
        for node, src in group:
            w, cand, role = arrays[src["partition"]]
            lo, hi = int(src["candidate_start"]), int(src["candidate_stop"])
            local, assigned = cand[lo:hi], role[lo:hi]
            keep = np.isin(assigned["role"], [1, 2])
            local, assigned = local[keep], assigned[keep]
            require(np.all(assigned["tile"] == tile), "Wrong tile assignment")
            require(np.all(local["origin_day"].astype(np.int64) == ANCHOR + 7 * (local["target_week"].astype(np.int64) - 1)), "Origin mismatch")
            selected.append((node, src, local, assigned))
        weeks = [v[2]["target_week"] for v in selected if len(v[2])]
        if not weeks:
            continue
        first, last = int(min(x.min() for x in weeks)) - 12, int(max(x.max() for x in weeks))
        n, t = len(group), last - first + 1
        values = np.full((n, t), np.nan, dtype=np.float64)
        release = np.full((n, t), np.iinfo(np.int32).max, dtype=np.int32)
        roles = np.zeros((n, t), dtype=np.uint8)
        adaptation = np.zeros((n, t), dtype=bool)
        ids, medians = [], []
        scaler_id = group[0][0]["scaler_id"]
        sc = scalers[scaler_id]
        code = CORE.index(group[0][0]["constituent"])
        for j, (node, src, local, assigned) in enumerate(selected):
            require(node["scaler_id"] == scaler_id, "Mixed regional panel")
            w = arrays[src["partition"]][0][int(src["weekly_start"]):int(src["weekly_stop"])]
            sid = int(node["station_index"])
            require(np.all(w["station"] == sid), "Mixed station history")
            require(np.all(w["all_days_available_at"].astype(np.int64) == w["last_observed_day"].astype(np.int64) + 7), "Registered reporting delay changed")
            keep = (w["week"] >= first) & (w["week"] <= last) & (w["all_days_available_at"] <= validation_end)
            ww = w[keep]
            positions = ww["week"].astype(np.int64) - first
            values[j, positions] = ww["value"]
            release[j, positions] = ww["all_days_available_at"]
            pp = local["target_week"].astype(np.int64) - first
            roles[j, pp], adaptation[j, pp] = assigned["role"], assigned["adaptation"]
            require(np.isfinite(values[j, pp]).all(), "Observed target absent")
            ids.append(sid); medians.append(float(node["training_median"]))
        count = [int((roles == k).sum()) for k in (1, 2)] + [int(adaptation.sum())]
        counts[code] += count
        filename = "tile_%05d.npz" % tile
        np.savez(folder / filename, values=values, release=release, roles=roles, adaptation=adaptation,
                 first_week=np.int32(first), stations=np.asarray(ids, dtype=np.int32),
                 medians=np.asarray(medians), minimum=np.float64(sc["minimum"]), scale=np.float64(sc["scale"]))
        catalog.append({"tile": tile, "panel": panel_ids[scaler_id], "panel_id": scaler_id,
            "constituent": CORE[code], "nodes": n, "training_cells": count[0], "validation_cells": count[1],
            "adaptation_cells": count[2], "file": str(Path("tiles") / filename), "sha256": sha(folder / filename)})
    require(int(counts[:, 0].sum()) == b["training_rows"] and int(counts[:, 1].sum()) == b["validation_rows"], "Baseline/neural target coverage differs")
    for i, code in enumerate(CORE):
        s = load(baseline / "features" / code / "summary.json")
        require(list(counts[i, :2]) == [s["training_rows"], s["validation_rows"]], "Constituent coverage differs: " + code)
    support = {r["region_id"] + "|" + r["constituent"]: r for r in rows(contract / "region_training_support.csv")}
    eligible = [p for p in panels if boolean(support[p]["s1_selection_feasible"])]
    for filename, value in (("policy.json", POLICY), ("panels.json", panels), ("regional_panels.json", eligible)):
        dump(run / filename, value)
    result = {"status": "neural_panels_complete", "model": MODEL_ID, "baseline": str(baseline),
        "baseline_summary_sha256": sha(baseline / "report/summary.json"), "contract": str(contract),
        "contract_summary_sha256": sha(contract / "summary.json"), "policy_sha256": sha(run / "policy.json"),
        "panels_sha256": sha(run / "panels.json"), "regional_panels_sha256": sha(run / "regional_panels.json"),
        "training_cells": int(counts[:, 0].sum()), "validation_cells": int(counts[:, 1].sum()),
        "adaptation_cells": int(counts[:, 2].sum()), "tiles": catalog,
        "regional_comparison_panels": len(eligible), "test_evaluation": False,
        "query_targets_materialized": False, "author_wavelet_settings_verified": False}
    dump(run / "dataset.json", result)
    print("NEURAL_PANELS_READY", result["training_cells"], result["validation_cells"], len(catalog), flush=True)
    return result


def download_backbone(run):
    dest = Path(run) / "gpt2_model.safetensors"
    if dest.exists():
        checked(dest, GPT_SHA256)
        return dest
    url = "https://huggingface.co/%s/resolve/%s/model.safetensors" % (GPT_REPOSITORY, GPT_REVISION)
    tmp = dest.with_suffix(".partial")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
                size = 0
                while True:
                    block = response.read(8 * 1024 * 1024)
                    if not block:
                        break
                    size += len(block)
                    require(size <= 800 * 1024**2, "Unexpected checkpoint size")
                    out.write(block)
            checked(tmp, GPT_SHA256)
            os.replace(tmp, dest)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)
    m = WaterUTP(); m.pretrained(dest)
    m.eval()
    with torch.no_grad():
        y = m(torch.zeros(1, 5, 12, 2))
    require(y.shape == (1, 5) and torch.isfinite(y).all(), "Pretrained forward failed")
    dump(Path(run) / "backbone.json", {"repository": GPT_REPOSITORY, "revision": GPT_REVISION,
         "source_sha256": GPT_SHA256, "active_blocks": 2, "parameter_accounting": m.stage(False),
         "pretrained_forward_verified": True})
    print("PRETRAINED_GPT2_READY", flush=True)
    return dest


def fill(raw, medians):
    """Batch,node,12 causal carry of at most two original bins, else fitted median."""
    require(raw.ndim == 3 and raw.shape[2] == 12, "Invalid input histories")
    out = raw.copy()
    last = np.full(raw.shape[:2], -1, dtype=np.int64)
    for i in range(12):
        known = np.isfinite(raw[..., i])
        last[known] = i
        out[..., i] = np.where(known, raw[..., i], medians[None, :])
        carry = (~known) & (last >= 0) & (i - last <= 2)
        b, n = np.where(carry)
        out[b, n, i] = raw[b, n, last[b, n]]
    require(np.isfinite(out).all(), "Nonfinite filled input")
    return out


class Dataset:
    def __init__(self, run):
        self.run = Path(run)
        self.meta = load(self.run / "dataset.json")
        checked(self.run / "policy.json", self.meta["policy_sha256"])
        checked(self.run / "panels.json", self.meta["panels_sha256"])
        checked(self.run / "regional_panels.json", self.meta["regional_panels_sha256"])
        require(load(self.run / "policy.json") == POLICY, "Policy changed")
        self.tiles = {}
        self.info = {}
        for info in self.meta["tiles"]:
            with np.load(checked(self.run / info["file"], info["sha256"]), allow_pickle=False) as z:
                self.tiles[info["tile"]] = {k: z[k] for k in z.files}
            self.info[info["tile"]] = info
        self.regional = load(self.run / "regional_panels.json")

    def schedule(self, role, panel=None):
        batches = []
        cells = 0
        for tile, z in self.tiles.items():
            if panel is not None and self.info[tile]["panel_id"] != panel:
                continue
            mask = z["adaptation"] if role == "adaptation" else z["roles"] == int(role)
            cells += int(mask.sum())
            origins = np.flatnonzero(mask.any(0))
            for start in range(0, len(origins), 16):
                batches.append((tile, origins[start:start + 16].copy()))
        return batches, cells

    def batch(self, key, role):
        tile, offsets = key
        z = self.tiles[tile]
        offsets = np.asarray(offsets, dtype=np.int64)
        require(np.all(offsets >= 12), "Missing calendar history")
        weeks = int(z["first_week"]) + offsets
        origin = ANCHOR + 7 * (weeks - 1)
        hist = offsets[:, None] - np.arange(12, 0, -1)[None, :]
        raw = z["values"][:, hist].transpose(1, 0, 2).copy()
        available = z["release"][:, hist].transpose(1, 0, 2) <= origin[:, None, None]
        raw[~available] = np.nan
        complete = (fill(raw, z["medians"]) - float(z["minimum"])) / float(z["scale"])
        x = np.stack((complete, haar_trend(complete)), axis=-1).astype(np.float32)
        y = z["values"][:, offsets].T.copy()
        mask = (z["adaptation"] if role == "adaptation" else z["roles"] == int(role))[:, offsets].T.copy()
        require(mask.any() and np.isfinite(y[mask]).all() and np.isfinite(x).all(), "Invalid supervised window")
        require(np.all(np.isfinite(raw).sum(-1)[mask] >= 3), "Supervised history support differs")
        norm = np.where(mask, (y - float(z["minimum"])) / float(z["scale"]), 0).astype(np.float32)
        return x, norm, mask, raw, y, weeks


def metric_rows(a, mode, seed):
    result = []
    for code in range(10):
        for panel in [-1] + sorted(map(int, np.unique(a["panel"][a["constituent"] == code]))):
            hit = a["constituent"] == code
            if panel >= 0:
                hit &= a["panel"] == panel
            r = a[hit]
            if not len(r):
                continue
            e, p = r["prediction"] - r["y"], r["persistence"] - r["y"]
            mse, reference = float(np.mean(e**2)), float(np.mean(p**2))
            denom = float(np.abs(r["y"]).sum())
            result.append({"mode": mode, "seed": seed, "constituent": CORE[code], "panel": panel,
                "samples": len(r), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(mse)),
                "mse": mse, "persistence_mse": reference, "mse_skill": 1 - mse/reference if reference > 0 else None,
                "wmape_pct": 100 * float(np.abs(e).sum())/denom if code not in (0, 2) and denom > 0 else None})
    return result


def evaluate(model, data, batches, save_predictions=False):
    model.eval()
    total, count, predictions = 0.0, 0, []
    with torch.no_grad():
        for key in batches:
            x, y, mask, raw, physical, weeks = data.batch(key, 2)
            pred = model(torch.from_numpy(x)).numpy()
            require(np.isfinite(pred[mask]).all(), "Nonfinite validation prediction")
            total += float(np.square(pred[mask].astype(np.float64) - y[mask]).sum())
            count += int(mask.sum())
            if save_predictions:
                tile, _ = key
                z, info = data.tiles[tile], data.info[tile]
                b, n = np.where(mask)
                newest = np.max(np.where(np.isfinite(raw), np.arange(12)[None, None, :], -1), axis=-1)
                require(np.all(newest[mask] >= 0), "Missing persistence history")
                a = np.empty(len(b), dtype=PRED)
                a["constituent"], a["panel"], a["tile"] = CORE.index(info["constituent"]), info["panel"], tile
                a["station"], a["target_week"] = z["stations"][n], weeks[b]
                a["y"] = physical[b, n]
                a["prediction"] = pred[b, n].astype(np.float64) * float(z["scale"]) + float(z["minimum"])
                a["persistence"] = raw[b, n, newest[b, n]]
                predictions.append(a)
    require(count > 0, "No validation cells")
    return total / count, count, np.concatenate(predictions) if save_predictions else None


def atomic_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    dump(path.with_suffix(".sha256.json"), {"sha256": sha(path)})


def checkpoint(path):
    path = Path(path)
    checked(path, load(path.with_suffix(".sha256.json"))["sha256"])
    # Only this campaign's own verified checkpoint, never arbitrary external pickle.
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(run, data, seed, mode, panel=None):
    require(seed in SEEDS and mode in ("global", "S1", "S3"), "Invalid fitting arm")
    global_dir = Path(run) / ("global_seed%d" % seed)
    if mode == "global":
        out = global_dir
    else:
        require(panel in data.regional, "Panel not registered for regional comparison")
        number = load(Path(run) / "panels.json").index(panel)
        out = Path(run) / "regional" / ("seed%d_panel%04d_%s" % (seed, number, mode))
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = {"dataset_sha256": sha(Path(run) / "dataset.json"), "policy_sha256": sha(Path(run) / "policy.json"),
                   "seed": seed, "mode": mode, "panel": panel, "model_id": MODEL_ID}
    if mode != "global":
        parent_path = global_dir / ("best.pt" if mode == "S1" else "initial.pt")
        fingerprint["parent_checkpoint_sha256"] = sha(parent_path)
    if (out / "summary.json").exists():
        s = load(out / "summary.json")
        require(s["identity"] == fingerprint and s["status"] == "neural_fit_complete", "Wrong existing run")
        checked(out / "validation_predictions.npy", s["prediction_sha256"])
        checkpoint(out / "best.pt")
        print("NEURAL_FIT_ALREADY_COMPLETE", seed, mode, panel, flush=True)
        return
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = WaterUTP()
    start_epoch, best, bad = 0, float("inf"), 0
    if mode == "global":
        model.pretrained(Path(run) / "gpt2_model.safetensors")
        if not (out / "initial.pt").exists():
            atomic_checkpoint(out / "initial.pt", {"identity": fingerprint, "model": model.state_dict()})
        else:
            initial = checkpoint(out / "initial.pt")
            require(initial["identity"] == fingerprint, "Initial checkpoint identity differs")
            model.load_state_dict(initial["model"], strict=True)
    else:
        source = global_dir / ("best.pt" if mode == "S1" else "initial.pt")
        parent = checkpoint(source)
        require(parent["identity"]["seed"] == seed and parent["identity"]["dataset_sha256"] == fingerprint["dataset_sha256"], "Wrong global parent")
        model.load_state_dict(parent["model"], strict=True)
        fingerprint["parent_checkpoint_sha256"] = sha(source)
    accounting = model.stage(mode == "S1")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=POLICY["learning_rate"])
    if (out / "last.pt").exists():
        state = checkpoint(out / "last.pt")
        require(state["identity"] == fingerprint, "Resume identity changed")
        model.load_state_dict(state["model"], strict=True); opt.load_state_dict(state["optimizer"])
        start_epoch, best, bad = state["next_epoch"], state["best"], state["bad"]
        torch.set_rng_state(state["torch_rng"])
    training_role = "adaptation" if mode == "S1" else 1
    train_batches, train_cells = data.schedule(training_role, panel)
    val_batches, val_cells = data.schedule(2, panel)
    require(train_cells > 0 and val_cells > 0, "Empty fitting/validation arm")
    if mode == "global":
        require(train_cells == data.meta["training_cells"] and val_cells == data.meta["validation_cells"], "Global coverage mismatch")
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    dump(out / "configuration.json", {"identity": fingerprint, "parameter_accounting": accounting,
         "training_cells_per_epoch": train_cells, "validation_cells": val_cells, "batch_count": len(train_batches)})
    print("NEURAL_TRAINING_START", seed, mode, panel, train_cells, val_cells, flush=True)
    started = time.monotonic()
    for epoch in range(start_epoch, POLICY["maximum_epochs"]):
        if bad >= POLICY["patience"]:
            break
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train_batches))
        loss_total, seen = 0.0, 0
        ep_start = time.monotonic()
        for step, position in enumerate(order):
            x, y, mask, _, _, _ = data.batch(train_batches[int(position)], training_role)
            opt.zero_grad(set_to_none=True)
            loss = masked_mse(model(torch.from_numpy(x)), torch.from_numpy(y), torch.from_numpy(mask))
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Nonfinite gradient")
            opt.step()
            n = int(mask.sum()); seen += n; loss_total += float(loss.detach()) * n
            if (step + 1) % 100 == 0:
                print("NEURAL_PROGRESS", seed, mode, panel, "epoch", epoch + 1, "batch", step + 1, "/", len(order), flush=True)
        require(seen == train_cells, "Not every eligible cell was used in epoch")
        value, nval, _ = evaluate(model, data, val_batches)
        require(nval == val_cells, "Incomplete validation")
        if value < best:
            best, bad = value, 0
            atomic_checkpoint(out / "best.pt", {"identity": fingerprint, "model": model.state_dict(), "epoch": epoch + 1, "validation_mse": value})
        else:
            bad += 1
        for name, parameter in model.named_parameters():
            if name in frozen:
                require(torch.equal(parameter.detach(), frozen[name]), "Frozen attention changed")
        atomic_checkpoint(out / "last.pt", {"identity": fingerprint, "model": model.state_dict(), "optimizer": opt.state_dict(),
             "next_epoch": epoch + 1, "best": best, "bad": bad, "torch_rng": torch.get_rng_state()})
        record = {"epoch": epoch + 1, "training_mse": loss_total / seen, "validation_mse": value,
                  "training_cells": seen, "validation_cells": nval, "seconds": time.monotonic() - ep_start}
        with (out / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print("NEURAL_EPOCH_COMPLETE", seed, mode, panel, json.dumps(record), flush=True)
    selected = checkpoint(out / "best.pt")
    model.load_state_dict(selected["model"], strict=True)
    _, count, pred = evaluate(model, data, val_batches, True)
    require(count == val_cells, "Prediction count mismatch")
    keys = np.array(list(zip(pred["constituent"], pred["station"], pred["target_week"])), dtype=np.int64)
    require(len(np.unique(keys, axis=0)) == len(pred), "Duplicate prediction cells")
    np.save(out / "validation_predictions.npy", pred, allow_pickle=False)
    table(out / "validation_metrics.csv", metric_rows(pred, "S2" if mode == "global" else mode, seed))
    summary = {"status": "neural_fit_complete", "identity": fingerprint, "training_cells_per_epoch": train_cells,
        "validation_cells": val_cells, "selected_epoch": selected["epoch"], "selected_validation_mse": selected["validation_mse"],
        "training_seconds_this_invocation": time.monotonic() - started, "parameter_accounting": accounting,
        "stopping_reason": "validation_patience" if bad >= POLICY["patience"] else "maximum_epochs",
        "llm_trained": True, "regional_finetuning_performed": mode == "S1", "test_evaluation": False,
        "development_query_scored": False, "exact_reference_replication": False,
        "prediction_sha256": sha(out / "validation_predictions.npy"), "best_checkpoint_sha256": sha(out / "best.pt")}
    dump(out / "summary.json", summary)
    print("NEURAL_FIT_COMPLETE", seed, mode, panel, flush=True)
    

def sorted_predictions(a):
    return a[np.lexsort((a["target_week"], a["station"], a["constituent"]))]


def agree(a, b):
    require(len(a) == len(b), "Comparison cohort length differs")
    for field in ("constituent", "panel", "station", "target_week", "y", "persistence"):
        require(np.array_equal(a[field], b[field]), "Comparison cohort differs: " + field)


def report(run):
    run = Path(run)
    meta = load(run / "dataset.json")
    baseline = Path(meta["baseline"])
    checked(baseline / "report/summary.json", meta["baseline_summary_sha256"])
    regional = load(run / "regional_panels.json")
    panels = load(run / "panels.json")
    all_metrics, matched_metrics, comparisons = [], [], []
    for seed in SEEDS:
        global_folder = run / ("global_seed%d" % seed)
        gs = load(global_folder / "summary.json")
        require(gs["status"] == "neural_fit_complete", "Global training incomplete")
        global_pred = sorted_predictions(np.load(checked(global_folder / "validation_predictions.npy", gs["prediction_sha256"]), allow_pickle=False))
        require(len(global_pred) == meta["validation_cells"], "Global validation count differs")
        all_metrics.extend(rows(global_folder / "validation_metrics.csv"))
        baseline_predictions = {name: global_pred.copy() for name in ("ridge_pooled", "random_forest_pooled", "training_station_median", "persistence")}
        for ci, code in enumerate(CORE):
            summary = load(baseline / "models" / code / "summary.json")
            path = checked(baseline / "models" / code / "validation_predictions.npz", summary["output_hashes"]["validation_predictions.npz"])
            with np.load(path, allow_pickle=False) as z:
                record = z["records"]
                order = np.lexsort((record["target_week"], record["station"]))
                record = record[order]
                mask = global_pred["constituent"] == ci
                a = global_pred[mask]
                require(len(a) == len(record), "Neural/baseline validation lengths differ")
                for field in ("station", "target_week", "panel", "y", "persistence"):
                    require(np.array_equal(a[field], record[field]), "Neural/baseline cohort mismatch: " + field)
                for name in baseline_predictions:
                    baseline_predictions[name]["prediction"][mask] = z[name][order]
        pooled = {name: [] for name in ("S1", "S2", "S3")}
        matched_ids = []
        for panel in regional:
            pid = panels.index(panel)
            pair = {"S2": global_pred[global_pred["panel"] == pid]}
            for mode in ("S1", "S3"):
                folder = run / "regional" / ("seed%d_panel%04d_%s" % (seed, pid, mode))
                state = load(folder / "summary.json")
                require(state["status"] == "neural_fit_complete", "Incomplete neural regional arm")
                a = np.load(checked(folder / "validation_predictions.npy", state["prediction_sha256"]), allow_pickle=False)
                pair[mode] = sorted_predictions(a)
                agree(pair["S2"], pair[mode])
                all_metrics.extend(rows(folder / "validation_metrics.csv"))
            metrics = {mode: metric_rows(a, mode, seed)[0] for mode, a in pair.items()}
            row = {"seed": seed, "panel_id": panel, "samples": len(pair["S2"]),
                   "S1_mse": metrics["S1"]["mse"], "S2_mse": metrics["S2"]["mse"], "S3_mse": metrics["S3"]["mse"],
                   "S1_minus_S2_mae": metrics["S1"]["mae"] - metrics["S2"]["mae"],
                   "S1_minus_S3_mae": metrics["S1"]["mae"] - metrics["S3"]["mae"],
                   "adaptation_mse_reduction": 1 - metrics["S1"]["mse"]/metrics["S2"]["mse"] if metrics["S2"]["mse"] > 0 else None}
            comparisons.append(row); matched_ids.append(pid)
            for mode in pooled:
                pooled[mode].append(pair[mode])
        for mode, pieces in pooled.items():
            if pieces:
                matched_metrics.extend(r for r in metric_rows(np.concatenate(pieces), mode, seed) if r["panel"] == -1)
        for name, a in baseline_predictions.items():
            hit = np.isin(a["panel"], matched_ids)
            if hit.any():
                matched_metrics.extend(r for r in metric_rows(a[hit], name, seed) if r["panel"] == -1)
    out = run / "report"
    out.mkdir(exist_ok=True)
    table(out / "validation_metrics.csv", all_metrics)
    if comparisons:
        table(out / "paired_regional_comparisons.csv", comparisons)
        table(out / "matched_validation_metrics.csv", matched_metrics)
    summary = {"status": "gpt2_development_campaign_complete", "global_models": len(SEEDS),
        "regional_models": len(SEEDS) * len(regional) * 2, "comparison_panels": len(regional),
        "baseline_predictions_reused_not_refitted": True, "neural_baseline_cohort_reconciled": True,
        "seeds": SEEDS, "test_evaluation": False, "development_query_scored": False,
        "exact_reference_replication": False, "author_wavelet_settings_verified": False}
    dump(out / "summary.json", summary)
    print("GPT2_DEVELOPMENT_CAMPAIGN_COMPLETE", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "global", "regional", "report"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--baseline", default=str(Path.home() / "hpc/hydrocast-llm/results/reference_training_a1_parallel_3129345"))
    parser.add_argument("--task", type=int, default=0)
    args = parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")), "Compute allocation required")
    torch.set_num_threads(max(1, min(40, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))))
    torch.set_num_interop_threads(1)
    require(hasattr(torch.nn.functional, "scaled_dot_product_attention"), "PyTorch 2.0 or newer required")
    run = Path(args.run)
    if args.stage == "prepare":
        import safetensors
        print("NEURAL_ENVIRONMENT", torch.__version__, np.__version__, safetensors.__version__, flush=True)
        prepare(run, args.baseline)
        download_backbone(run)
        dump(run / "preparation_complete.json", {"dataset_sha256": sha(run / "dataset.json"), "backbone_sha256": GPT_SHA256,
             "source_hashes": {p.name: sha(p) for p in run.glob("*.py")}})
        print("NEURAL_PREPARATION_COMPLETE", flush=True)
    else:
        ready = load(run / "preparation_complete.json")
        checked(run / "dataset.json", ready["dataset_sha256"])
        checked(run / "gpt2_model.safetensors", ready["backbone_sha256"])
        for name, wanted in ready["source_hashes"].items():
            checked(run / name, wanted)
        if args.stage == "report":
            report(run)
        else:
            data = Dataset(run)
            if args.stage == "global":
                require(0 <= args.task < 3, "Invalid global seed task")
                fit(run, data, SEEDS[args.task], "global")
            else:
                require(0 <= args.task < 30, "Invalid regional task")
                seed, shard = SEEDS[args.task // 10], args.task % 10
                for i, panel in enumerate(data.regional):
                    if i % 10 == shard:
                        fit(run, data, seed, "S1", panel)
                        fit(run, data, seed, "S3", panel)
                print("NEURAL_REGIONAL_TASK_COMPLETE", args.task, flush=True)


if __name__ == "__main__":
    main()
