"""Actual full-eligible-row classical training on amendment A1, validation only.

Each constituent has a pooled-across-regions ridge and random-forest model.
No LLM or S1 fine-tuning claim. Features: 12 as-of station lags, their observed
masks, observed-bin count, and newest-observation age. No future/query rows are
materialized. Fixed hyperparameters, one seed, no validation-driven search.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date
import importlib.metadata as md
import json
import os
from pathlib import Path
import time

import numpy as np

try:
    from . import represented_contract as rc
except ImportError:
    import represented_contract as rc

VERSION = "classical-training-a1-v1"
CORE = rc.CORE
FEATURES = ["lag_bin_%02d" % i for i in range(12)] + ["observed_%02d" % i for i in range(12)] + ["observed_fraction", "newest_age_fraction"]
DATA_DTYPE = np.dtype([("station", "<i4"), ("panel", "<i4"), ("target_week", "<i4"),
    ("origin_day", "<i4"), ("role", "u1"), ("y", "<f8"), ("minimum", "<f8"),
    ("scale", "<f8"), ("persistence", "<f8"), ("station_median", "<f8")])
DAILY = np.dtype([("station", "<i4"), ("day", "<i4"), ("available_day", "<i4"),
    ("value", "<f8"), ("raw_rows", "<u4"), ("distinct_samples", "<u4")])
FOREST = {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 10,
          "max_features": 1.0, "bootstrap": True, "max_samples": None,
          "random_state": 42, "criterion": "squared_error"}


def checked(path, expected=None):
    p = Path(path)
    rc.require(p.is_file() and not p.is_symlink(), "Missing/unexpected input: " + str(p))
    got = rc.sha(p)
    rc.require(expected is None or expected == got, "Checksum mismatch: " + str(p))
    return p


def array(path, dtype=None, expected=None):
    a = np.load(checked(path, expected), allow_pickle=False, mmap_mode="r")
    rc.require(dtype is None or (a.ndim == 1 and a.dtype == dtype), "Unexpected array dtype: " + str(path))
    return a


def preflight():
    import sklearn
    import scipy
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    result = {k: md.version(k) for k in ("numpy", "scipy", "scikit-learn", "joblib")}
    print("TRAINING_ENVIRONMENT_READY", json.dumps(result), flush=True)
    return result


def raw_lags(daily, weekly, candidates):
    """Vectorized exact as-of weekly reader for the registered constant 7-day lag.

    Weekly origins fall at week ends. With day+7 availability, each historical
    bin is wholly available or wholly unavailable; the last bin is unavailable.
    Validate that invariant from daily records before using this optimization.
    """
    rc.require(daily.dtype == DAILY and weekly.dtype == rc.WEEKLY and candidates.dtype == rc.CANDIDATE, "Schema mismatch")
    rc.require(len(daily) > 0 and len(weekly) > 0, "Empty station history")
    station = int(daily["station"][0])
    rc.require(np.all(daily["station"] == station) and np.all(weekly["station"] == station)
               and np.all(candidates["station"] == station), "Mixed station slices")
    rc.require(np.all(np.diff(daily["day"]) > 0) and np.all(np.diff(weekly["week"]) > 0), "Unsorted history")
    rc.require(np.all(daily["available_day"].astype(np.int64) == daily["day"].astype(np.int64) + 7), "Reporting delay changed")
    rc.require(np.all(weekly["all_days_available_at"].astype(np.int64) == weekly["last_observed_day"].astype(np.int64) + 7), "Weekly availability changed")
    origins = candidates["origin_day"].astype(np.int64)
    rc.require(np.all(origins == rc.ANCHOR + 7 * (candidates["target_week"].astype(np.int64) - 1)), "Origin mismatch")
    targets = candidates["target_week"].astype(np.int64)[:, None] - np.arange(12, 0, -1)[None, :]
    pos = np.searchsorted(weekly["week"], targets)
    safe = np.minimum(pos, len(weekly) - 1)
    present = (pos < len(weekly)) & (weekly["week"][safe] == targets)
    available = present & (weekly["all_days_available_at"][safe] <= origins[:, None])
    raw = np.where(available, weekly["value"][safe], np.nan)
    newest = np.max(np.where(available, weekly["last_observed_day"][safe], -1000000000), axis=1)
    age = origins - newest
    rc.require(np.array_equal(available.sum(axis=1), candidates["observed_history_bins"]), "Observed-history mismatch")
    rc.require(np.array_equal(age, candidates["newest_observation_age_days"]), "History-age mismatch")
    rc.require(np.all((available.sum(axis=1) >= 3) & (age <= 28) & (age >= 0)), "Ineligible candidate")
    return raw, available, age


def features(raw, mask, age, median, minimum, scale):
    rc.require(raw.ndim == 2 and raw.shape[1] == 12 and raw.shape == mask.shape, "Bad history shape")
    rc.require(np.array_equal(np.isfinite(raw), mask), "Bad observed mask")
    rc.require(np.isfinite([median, minimum, scale]).all() and scale > 0, "Bad training-only transform")
    out = raw.copy()
    last = np.full(len(raw), -1, dtype=np.int64)
    for j in range(12):
        observed = mask[:, j]
        last[observed] = j
        use = (~observed) & (last >= 0) & (j - last <= 2)
        out[~observed, j] = median
        ii = np.flatnonzero(use)
        out[ii, j] = raw[ii, last[ii]]  # Never propagate a previously filled bin.
    x = np.column_stack(((out - minimum) / scale, mask.astype(np.float64), mask.mean(axis=1), age / 28.0))
    newest = np.max(np.where(mask, np.arange(12)[None, :], -1), axis=1)
    rc.require(np.all(newest >= 0), "Persistence unavailable")
    persistence = raw[np.arange(len(raw)), newest]
    rc.require(np.isfinite(x).all(), "Nonfinite feature")
    x = x.astype(np.float32)
    rc.require(np.isfinite(x).all(), "Feature overflow in float32")
    return x, persistence


def prepare(contract, out):
    contract, out = Path(contract).resolve(), Path(out).resolve()
    rc.require(not out.exists(), "Refusing to overwrite prepared data")
    summary = rc.load(checked(contract / "summary.json"))
    rc.require(summary["status"] == "development_panel_contract_v2_complete" and summary["amendment"] == rc.AMENDMENT, "Wrong contract")
    rc.require(summary["explicit_fold4_reserved"] and summary["reserved_nodes_excluded_from_context"] and not summary["test_evaluation"], "Protection flags differ")
    for name in ("model_nodes.csv", "transforms.json", "station_exclusion_groups.csv", "constituent_role_counts.csv"):
        checked(contract / name, summary["output_hashes"][name])
    panel = Path(summary["panel_index"])
    index = rc.load(checked(panel / "summary.json"))
    for name in ("node_index.csv", "source_arrays.json"):
        checked(panel / name, index["output_hashes"][name])
    node_index, selected = rc.rows(panel / "node_index.csv"), rc.rows(contract / "model_nodes.csv")
    transforms = rc.load(contract / "transforms.json")
    reservations = {int(r["station_index"]): rc.boolean(r["reserved"]) for r in rc.rows(contract / "station_exclusion_groups.csv")}
    src = rc.load(panel / "source_arrays.json")
    counts = {r["constituent"]: r for r in rc.rows(contract / "constituent_role_counts.csv")}
    panels = sorted(transforms)
    panel_number = {p: i for i, p in enumerate(panels)}
    bypart = defaultdict(list)
    for row in selected:
        node = node_index[int(row["node_index_row"])]
        rc.require(row["station_id"] == node["station_id"] and row["constituent"] == node["constituent"], "Model/index identity mismatch")
        rc.require(not reservations[int(row["station_index"])], "Protected station entered feature selection")
        bypart[node["partition"]].append((row, node))
    out.mkdir(mode=0o700, parents=True)
    rc.dump(out / "panels.json", panels)
    reports = []
    for code in CORE:
        folder = out / code
        folder.mkdir()
        nt = int(counts[code][rc.ROLE[1]])
        nv = int(counts[code][rc.ROLE[2]])
        report = {"constituent": code, "training_rows": nt, "validation_rows": nv,
                  "status": "prepared" if nt and nv else "insufficient_support"}
        outputs, handles, positions = {}, {}, {1: 0, 2: 0}
        for role, name, n in ((1, "train", nt), (2, "validation", nv)):
            if n:
                handles[(role, "x")] = np.lib.format.open_memmap(folder / (name + "_x.npy"), mode="w+", dtype=np.float32, shape=(n, len(FEATURES)))
                handles[(role, "records")] = np.lib.format.open_memmap(folder / (name + "_records.npy"), mode="w+", dtype=DATA_DTYPE, shape=(n,))
        for part in sorted(bypart, key=int):
            group = [(a, b) for a, b in bypart[part] if a["constituent"] == code]
            if not group:
                continue
            loaded = {}
            for name, dtype in (("daily_exact.npy", DAILY), ("weekly_observed.npy", rc.WEEKLY), ("candidate_windows.npy", rc.CANDIDATE)):
                info = src[part][name]
                loaded[name] = array(info["path"], dtype, info["sha256"])
            d, w, c = (loaded[k] for k in ("daily_exact.npy", "weekly_observed.npy", "candidate_windows.npy"))
            role_name = "roles/%03d.npy" % int(part)
            role_arr = array(contract / role_name, rc.ASSIGNMENT, summary["output_hashes"][role_name])
            rc.require(len(role_arr) == len(c), "Misaligned roles")
            for row, node in group:
                lo, hi = int(node["candidate_start"]), int(node["candidate_stop"])
                roles, candidates = role_arr[lo:hi]["role"], c[lo:hi]
                keep = np.isin(roles, [1, 2])
                # Query targets (role 3) are never materialized or scored.
                candidates, roles = candidates[keep], roles[keep]
                if not len(candidates):
                    continue
                ds = d[int(node["daily_start"]):int(node["daily_stop"])]
                ws = w[int(node["weekly_start"]):int(node["weekly_stop"])]
                raw, mask, age = raw_lags(ds, ws, candidates)
                sc = transforms[row["scaler_id"]]
                median = float(row["training_median"])
                x, persistence = features(raw, mask, age, median, sc["minimum"], sc["scale"])
                yy = np.searchsorted(ws["week"], candidates["target_week"])
                rc.require(np.all(yy < len(ws)) and np.array_equal(ws["week"][yy], candidates["target_week"]), "Unmatched target")
                records = np.empty(len(candidates), dtype=DATA_DTYPE)
                records["station"], records["panel"] = int(row["station_index"]), panel_number[row["scaler_id"]]
                for key in ("target_week", "origin_day"):
                    records[key] = candidates[key]
                records["role"], records["y"] = roles, ws["value"][yy]
                records["minimum"], records["scale"] = sc["minimum"], sc["scale"]
                records["persistence"], records["station_median"] = persistence, median
                for role in (1, 2):
                    take = roles == role
                    n = int(take.sum())
                    if not n:
                        continue
                    start = positions[role]
                    stop = start + n
                    rc.require(stop <= len(handles[(role, "records")]), "Feature overrun")
                    handles[(role, "x")][start:stop] = x[take]
                    handles[(role, "records")][start:stop] = records[take]
                    positions[role] = stop
        rc.require(positions == {1: nt, 2: nv}, "Not all eligible rows materialized for " + code)
        for a in handles.values():
            a.flush()
        handles.clear()
        for p in folder.glob("*.npy"):
            outputs[p.name] = rc.sha(p)
        report["output_hashes"] = outputs
        rc.dump(folder / "summary.json", report)
        reports.append(report)
        print("BASELINE_FEATURES_READY", json.dumps({k: v for k, v in report.items() if k != "output_hashes"}), flush=True)
    rc.require(sum(r["training_rows"] for r in reports) == summary["candidate_role_counts"][rc.ROLE[1]], "Training totals differ")
    result = {"status": "baseline_features_complete", "version": VERSION, "contract": str(contract),
        "contract_summary_sha256": rc.sha(contract / "summary.json"), "features": FEATURES,
        "reports": reports, "full_eligible_training_used": True, "query_targets_materialized": False,
        "source_arrays_modified": False, "feature_scope": "station_history_only_no_region_context_or_wavelet",
        "training_rows": sum(r["training_rows"] for r in reports), "validation_rows": sum(r["validation_rows"] for r in reports),
        "output_hashes": {str(p.relative_to(out)): rc.sha(p) for p in out.rglob("summary.json")}}
    result["output_hashes"]["panels.json"] = rc.sha(out / "panels.json")
    rc.dump(out / "summary.json", result)
    print("BASELINE_DATASET_COMPLETE", result["training_rows"], result["validation_rows"], flush=True)
    return result


def metrics(y, prediction, reference, code):
    rc.require(len(y) > 0 and np.isfinite(y).all() and np.isfinite(prediction).all() and np.isfinite(reference).all(), "Invalid metric arrays")
    e, re = prediction - y, reference - y
    mse, ref_mse = float(np.mean(e * e)), float(np.mean(re * re))
    denom = float(np.abs(y).sum())
    return {"samples": len(y), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(mse)),
            "mse": mse, "persistence_mse": ref_mse, "mse_skill": 1.0 - mse / ref_mse if ref_mse > 0 else None,
            "wmape_pct": 100.0 * float(np.abs(e).sum()) / denom if code not in ("TEMP", "pH") and denom > 0 else None}


def fit_one(data, output, code, workers, forest_config=None):
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    data, output = Path(data).resolve(), Path(output).resolve()
    rc.require(code in CORE and workers >= 1 and not output.exists(), "Invalid training request/output exists")
    all_summary = rc.load(data / "summary.json")
    local_path = data / code / "summary.json"
    s = rc.load(checked(local_path, all_summary["output_hashes"][code + "/summary.json"]))
    output.mkdir(parents=True, mode=0o700)
    versions = preflight()
    if s["status"] != "prepared":
        rc.dump(output / "summary.json", {"status": "skipped_insufficient_support", "constituent": code,
            "training_rows": s["training_rows"], "validation_rows": s["validation_rows"], "models_fitted": 0})
        print("BASELINE_SKIPPED", code, flush=True)
        return
    arrays = {name: array(data / code / name, expected=h) for name, h in s["output_hashes"].items()}
    xtr, xva = arrays["train_x.npy"], arrays["validation_x.npy"]
    tr, va = arrays["train_records.npy"], arrays["validation_records.npy"]
    rc.require(tr.dtype == DATA_DTYPE and va.dtype == DATA_DTYPE and np.all(tr["role"] == 1) and np.all(va["role"] == 2), "Illegal training/validation roles")
    rc.require(len(xtr) == len(tr) == s["training_rows"] and len(xva) == len(va) == s["validation_rows"], "Row count mismatch")
    rc.require(np.isfinite(xtr).all() and np.isfinite(xva).all(), "Nonfinite predictors")
    rc.require(np.all(rc.ANCHOR + 7 * tr["target_week"].astype(np.int64) <= rc.day("2014-12-31")), "Training extends beyond cutoff")
    rc.require(np.all(rc.ANCHOR + 7 * va["target_week"].astype(np.int64) - 6 > rc.day("2014-12-31"))
               and np.all(rc.ANCHOR + 7 * va["target_week"].astype(np.int64) <= rc.day("2019-12-31")), "Validation outside declared period")
    ytr = (tr["y"] - tr["minimum"]) / tr["scale"]
    rc.require(np.isfinite(ytr).all(), "Nonfinite fitting labels")
    predictions = {"persistence": va["persistence"].copy(), "training_station_median": va["station_median"].copy()}
    timings, checkpoints = {}, {}
    rf = dict(FOREST if forest_config is None else forest_config)
    models = [("ridge_pooled", Ridge(alpha=1.0, solver="lsqr", tol=1e-6)),
              ("random_forest_pooled", RandomForestRegressor(n_jobs=workers, **rf))]
    for name, model in models:
        print("MODEL_TRAINING_START", code, name, "rows", len(tr), flush=True)
        start = time.monotonic()
        model.fit(xtr, ytr)
        timings[name] = time.monotonic() - start
        pred = model.predict(xva) * va["scale"] + va["minimum"]
        rc.require(np.isfinite(pred).all(), "Nonfinite predictions")
        path = output / (name + ".joblib")
        joblib.dump(model, path, compress=3)
        restored = joblib.load(path)  # Only our own freshly written checkpoint.
        replay = restored.predict(xva[:64]) * va["scale"][:64] + va["minimum"][:64]
        rc.require(np.allclose(pred[:64], replay, rtol=1e-12, atol=1e-12), "Checkpoint replay mismatch")
        checkpoints[name] = {"path": path.name, "sha256": rc.sha(path), "replay_verified": True}
        predictions[name] = pred
        print("MODEL_TRAINING_COMPLETE", code, name, "seconds", round(timings[name], 3), flush=True)
        del model, restored
    rows, panel_rows = [], []
    for name, pred in predictions.items():
        base = {"constituent": code, "model": name, "training_seconds": timings.get(name, 0.0)}
        rows.append({**base, **metrics(va["y"], pred, va["persistence"], code)})
        for pid in np.unique(va["panel"]):
            k = va["panel"] == pid
            panel_rows.append({"panel": int(pid), "constituent": code, "model": name,
                "stations": len(np.unique(va["station"][k])), **metrics(va["y"][k], pred[k], va["persistence"][k], code)})
    rc.table(output / "validation_metrics.csv", list(rows[0]), rows)
    rc.table(output / "panel_validation_metrics.csv", list(panel_rows[0]), panel_rows)
    np.savez_compressed(output / "validation_predictions.npz", records=np.asarray(va), **predictions)
    result = {"status": "baseline_training_complete", "version": VERSION, "constituent": code,
        "training_rows": len(tr), "validation_rows": len(va), "models_fitted": 2,
        "models": checkpoints, "seconds": timings, "forest_parameters": rf, "ridge_alpha": 1.0,
        "seed": 42, "full_eligible_training_rows_passed_to_fit": True, "hyperparameter_search": False,
        "interpretation": "pooled_across_regions_per_constituent_station_history_baselines",
        "source_permissions_approved": False, "formal_gate_approval": False,
        "llm_trained": False, "regional_finetuning_performed": False,
        "test_evaluation": False, "development_query_scored": False, "versions": versions,
        "input_summary_sha256": rc.sha(local_path),
        "output_hashes": {p.name: rc.sha(p) for p in output.iterdir() if p.is_file()}}
    rc.dump(output / "summary.json", result)
    print("CONSTITUENT_BASELINES_COMPLETE", code, flush=True)
    return result


def report(data, models, out):
    data, models, out = map(Path, (data, models, out))
    rc.require(not out.exists(), "Report output already exists")
    summaries, metrics_rows, panel_rows = [], [], []
    for code in CORE:
        p = models / code
        s = rc.load(p / "summary.json")
        rc.require(s["status"] in ("baseline_training_complete", "skipped_insufficient_support"), "Incomplete model: " + code)
        summaries.append(s)
        if s["status"] == "baseline_training_complete":
            for name in ("validation_metrics.csv", "panel_validation_metrics.csv", "validation_predictions.npz"):
                checked(p / name, s["output_hashes"][name])
            metrics_rows.extend(rc.rows(p / "validation_metrics.csv"))
            panel_rows.extend(rc.rows(p / "panel_validation_metrics.csv"))
    rc.require(metrics_rows, "No constituent has fitted models; see support summaries")
    out.mkdir(mode=0o700)
    rc.table(out / "validation_metrics.csv", list(metrics_rows[0]), metrics_rows)
    rc.table(out / "panel_validation_metrics.csv", list(panel_rows[0]), panel_rows)
    s = {"status": "full_training_baseline_campaign_complete", "version": VERSION,
         "trained_constituents": [r["constituent"] for r in summaries if r["models_fitted"]],
         "skipped_constituents": [r["constituent"] for r in summaries if not r["models_fitted"]],
         "fitted_model_count": sum(r["models_fitted"] for r in summaries),
         "training_rows": sum(r["training_rows"] for r in summaries if r["models_fitted"]),
         "validation_rows": sum(r["validation_rows"] for r in summaries if r["models_fitted"]),
         "llm_trained": False, "regional_finetuning_performed": False,
         "test_evaluation": False, "development_query_scored": False,
         "source_permissions_approved": False, "formal_gate_approval": False}
    rc.dump(out / "summary.json", s)
    print("ACTUAL_BASELINE_TRAINING_COMPLETE", json.dumps(s), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    a = sub.add_parser("prepare"); a.add_argument("--contract", required=True); a.add_argument("--out", required=True)
    a = sub.add_parser("fit"); a.add_argument("--data", required=True); a.add_argument("--out", required=True); a.add_argument("--constituent", choices=CORE, required=True); a.add_argument("--workers", type=int, default=8)
    a = sub.add_parser("report"); a.add_argument("--data", required=True); a.add_argument("--models", required=True); a.add_argument("--out", required=True)
    args = p.parse_args()
    rc.require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
        and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")), "Run in a Slurm compute allocation")
    if args.command == "preflight": preflight()
    elif args.command == "prepare": prepare(args.contract, args.out)
    elif args.command == "fit":
        rc.require(1 <= args.workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), "Workers exceed allocation")
        fit_one(args.data, args.out, args.constituent, args.workers)
    else: report(args.data, args.models, args.out)


if __name__ == "__main__":
    main()
