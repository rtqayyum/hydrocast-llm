"""Index completed daily/weekly ledgers into regional panels without refitting.

No archive access, calendar truncation, train/test assignment, imputation, or
normalization. Source arrays are immutable dependencies, not copied dense cubes.
The as-of reader returns incomplete RAW histories; fitting medians, node selection,
tiling and wavelet features belong to the subsequent frozen split/loader stage.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

VERSION = "regional-panel-index-v1"
ANCHOR = (date(1980, 1, 7) - date(1970, 1, 1)).days
CORE = ["TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN"]
DTYPES = {
    "daily_exact.npy": np.dtype([("station", "<i4"), ("day", "<i4"),
        ("available_day", "<i4"), ("value", "<f8"), ("raw_rows", "<u4"), ("distinct_samples", "<u4")]),
    "weekly_observed.npy": np.dtype([("station", "<i4"), ("week", "<i4"), ("value", "<f8"),
        ("observed_days", "u1"), ("last_observed_day", "<i4"), ("all_days_available_at", "<i4")]),
    "candidate_windows.npy": np.dtype([("station", "<i4"), ("target_week", "<i4"),
        ("origin_day", "<i4"), ("observed_history_bins", "u1"), ("newest_observation_age_days", "<i4")]),
}
FIELDS = {"daily_exact.npy": "day", "weekly_observed.npy": "week", "candidate_windows.npy": "target_week"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, records):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, path)


def iso(day):
    return (date(1970, 1, 1) + timedelta(days=int(day))).isoformat()


def years(days):
    return np.asarray(days, dtype="datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970


def offsets(array, ids):
    return np.column_stack((np.searchsorted(array["station"], ids, side="left"),
                            np.searchsorted(array["station"], ids, side="right")))


def validate_array(array, filename, nstations):
    require(array.ndim == 1 and array.dtype == DTYPES[filename], "Unexpected array schema: " + filename)
    if not len(array):
        return
    s, t = array["station"], array[FIELDS[filename]]
    require(np.all((s >= 0) & (s < nstations)), "Station index outside registry")
    require(np.all((s[1:] > s[:-1]) | ((s[1:] == s[:-1]) & (t[1:] > t[:-1]))),
            "Array not strictly station/time ordered: " + filename)
    if "value" in array.dtype.names:
        require(np.isfinite(array["value"]).all(), "Nonfinite observed values")
    if filename == "daily_exact.npy":
        require(np.all(array["available_day"].astype(np.int64) == t.astype(np.int64) + 7), "Availability delay changed")
    elif filename == "weekly_observed.npy":
        require(np.all((array["observed_days"] >= 1) & (array["observed_days"] <= 7)), "Observed-day count invalid")
    else:
        require(np.all(array["origin_day"] == ANCHOR + 7 * (t.astype(np.int64) - 1)), "Origin mismatch")
        require(np.all((array["observed_history_bins"] >= 3) & (array["observed_history_bins"] <= 11)), "History count invalid")
        require(np.all((array["newest_observation_age_days"] >= 0) & (array["newest_observation_age_days"] <= 28)), "Observation age invalid")


def asof_history(daily, origin, history_bins=12):
    """Single station, sorted daily records. No targets or fitted statistics read.

    Each bin uses only rows with day <= origin and available_day <= origin.
    Missing values stay NaN; the observation clock counts real measurements.
    """
    require(history_bins == 12 and (origin - ANCHOR) % 7 == 0, "Not a registered weekly origin")
    require(daily.dtype == DTYPES["daily_exact.npy"], "Unexpected daily dtype")
    if len(daily):
        require(np.all(daily["station"] == daily["station"][0]) and np.all(np.diff(daily["day"]) > 0), "Mixed or unordered station history")
    left, right = np.searchsorted(daily["day"], [origin - 84, origin], side="right")
    permitted = daily[left:right]
    permitted = permitted[permitted["available_day"] <= origin]
    raw = np.full(12, np.nan, dtype=np.float64)
    age = None
    if len(permitted):
        slot = ((permitted["day"].astype(np.int64) - (origin - 84) - 1) // 7).astype(int)
        n = np.bincount(slot, minlength=12)
        sums = np.bincount(slot, weights=permitted["value"], minlength=12)
        np.divide(sums, n, out=raw, where=n > 0)
        age = int(origin - permitted["day"].max())
    observed = np.isfinite(raw)
    eligible = bool(observed.sum() >= 3 and age is not None and 0 <= age <= 28)
    return raw, observed, age, eligible


def build(ledger, out):
    ledger, out = Path(ledger).resolve(), Path(out).resolve()
    require(ledger != out and not out.exists(), "Use a new output directory; existing outputs are never overwritten")
    summary, manifest, scan = (load(ledger / name) for name in ("summary.json", "manifest.json", "scan.json"))
    require(summary["status"] == "raw_exact_weekly_core_complete", "Incomplete reconstruction")
    require(summary["numeric_cache_policy"] == "python-float-cache-roundtrip-v1", "Uncorrected numeric policy")
    require(summary["core_constituents"] == CORE and not summary["training_validation_test_assigned"], "Unexpected corpus/split")
    cfg = manifest["config"]
    require(cfg["history_bins"] == 12 and cfg["reporting_delay_days"] == 7
            and cfg["week_anchor"] == "1980-01-07" and cfg["week_closed"] == "right", "Weekly rules differ")
    require(cfg["min_observed_history_bins"] == 3 and cfg["max_observation_age_days"] == 28, "Eligibility rules differ")
    for name, expected in summary["output_hashes"].items():
        require(Path(name).name == name and sha(ledger / name) == expected, "Summary output changed: " + name)
    require(sha(ledger / "station_regions.csv") == manifest["stations_sha256"], "Station regions changed")
    stations = rows(ledger / "station_regions.csv")
    require(len({s["station_id"] for s in stations}) == len(stations), "Duplicate station registry")
    require(all(int(s["station_index"]) == i and re.fullmatch(r"pfaf4:[0-9]{4}", s["region_id"])
                and s["status"] == "matched_reference_hierarchy" for i, s in enumerate(stations)), "Invalid region registry")
    sources = {str(ledger / name): sha(ledger / name) for name in
               ("summary.json", "manifest.json", "scan.json", "station_regions.csv", "core_reconstruction.csv", "region_weekly_support.csv")}
    parts = scan["partitions"]
    require(len(parts) == summary["partitions"] and [p["index"] for p in parts] == list(range(len(parts))), "Incomplete shard catalog")
    require(len(parts) == len(CORE) * cfg["station_buckets"], "Unexpected shard count")
    regions = sorted({s["region_id"] for s in stations})
    rid = {r: i for i, r in enumerate(regions)}
    station_region = np.array([rid[s["region_id"]] for s in stations], dtype=np.int32)
    out.mkdir()
    dump(out / "stage.json", {"status": "building", "version": VERSION, "ledger": str(ledger)})
    nodes, arrays, per_year, per_core = [], {}, defaultdict(Counter), defaultdict(Counter)
    checks = 0
    for part in parts:
        idx, code = part["index"], part["constituent"]
        require(code == CORE[idx // cfg["station_buckets"]] and part["bucket"] == idx % cfg["station_buckets"], "Shard identity mismatch")
        folder = ledger / "reduced" / ("%03d" % idx)
        ps = load(folder / "summary.json")
        require(ps["index"] == idx and ps["constituent"] == code and ps["input_sha256"] == part["sha256"], "Wrong reconstructed shard")
        require(ps["numeric_cache_policy"] == summary["numeric_cache_policy"], "Mixed numerical implementations")
        sources[str(folder / "summary.json")] = sha(folder / "summary.json")
        loaded = {}
        arrays[str(idx)] = {}
        for name in DTYPES:
            path = folder / name
            require(not path.is_symlink() and path.is_file(), "Missing/unexpected array link: " + str(path))
            expected = ps["output_hashes"][name]
            require(sha(path) == expected, "Derived array changed: " + str(path))
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            validate_array(a, name, len(stations))
            require(np.all(a["station"] % cfg["station_buckets"] == part["bucket"]), "Station bucket mismatch")
            loaded[name] = a
            st = path.stat()
            arrays[str(idx)][name] = {"path": str(path), "sha256": expected, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "rows": len(a)}
            field = {"daily_exact.npy": "exact_days", "weekly_observed.npy": "observed_weeks", "candidate_windows.npy": "candidate_target_weeks"}[name]
            require(len(a) == ps[field], "Shard length mismatch: " + name)
            per_core[code][field] += len(a)
            if len(a):
                days = a["day"].astype(np.int64) if name == "daily_exact.npy" else ANCHOR + 7 * a[FIELDS[name]].astype(np.int64)
                yy = years(days)
                require(np.all((yy >= 1) & (yy <= 9999)), "Year out of range")
                keys, nn = np.unique(station_region[a["station"]].astype(np.int64) * 10000 + yy, return_counts=True)
                for key, n in zip(keys, nn):
                    per_year[(regions[key // 10000], code, int(key % 10000))][field] += int(n)
        d, w, c = (loaded[n] for n in DTYPES)
        ids = np.unique(d["station"])
        require(np.array_equal(ids, np.unique(w["station"])), "Daily/weekly node mismatch")
        require(np.isin(c["station"], ids).all(), "Unknown candidate node")
        dd, ww, cc = (offsets(a, ids) for a in (d, w, c))
        for j, sid in enumerate(ids):
            s = stations[int(sid)]
            ds, ws, cs = (a[int(bounds[j, 0]):int(bounds[j, 1])] for a, bounds in ((d, dd), (w, ww), (c, cc)))
            require(np.isin(cs["target_week"], ws["week"]).all(), "Candidate lacks observed weekly target")
            nodes.append({"region_id": s["region_id"], "constituent": code, "station_index": int(sid),
                "station_id": s["station_id"], "partition": idx,
                "daily_start": int(dd[j, 0]), "daily_stop": int(dd[j, 1]),
                "weekly_start": int(ww[j, 0]), "weekly_stop": int(ww[j, 1]),
                "candidate_start": int(cc[j, 0]), "candidate_stop": int(cc[j, 1]),
                "first_day": int(ds["day"][0]), "last_day": int(ds["day"][-1]),
                "first_candidate_week": int(cs["target_week"][0]) if len(cs) else "",
                "last_candidate_week": int(cs["target_week"][-1]) if len(cs) else ""})
        # One first and one last candidate per partition verify the new causal reader.
        for row in (c[:1], c[-1:]) if len(c) else ():
            v = row[0]
            j = int(np.searchsorted(ids, v["station"]))
            ds = d[int(dd[j, 0]):int(dd[j, 1])]
            _, obs, age, eligible = asof_history(ds, int(v["origin_day"]))
            require(eligible and int(obs.sum()) == int(v["observed_history_bins"])
                    and age == int(v["newest_observation_age_days"]), "As-of reader disagrees with registered window")
            checks += 1
        if (idx + 1) % cfg["station_buckets"] == 0:
            print("CONSTITUENT_PANEL_INDEXED", code, json.dumps(dict(per_core[code])), flush=True)
    nodes.sort(key=lambda n: (n["region_id"], CORE.index(n["constituent"]), n["station_id"]))
    require(len({(n["constituent"], n["station_index"]) for n in nodes}) == len(nodes), "Node repeated across shards")
    catalog = []
    positions = defaultdict(list)
    for i, n in enumerate(nodes):
        positions[(n["region_id"], n["constituent"])].append(i)
    expected_regions = {(r["region_id"], r["constituent"]): r for r in rows(ledger / "region_weekly_support.csv")}
    require(set(positions) == set(expected_regions), "Regional membership changed")
    for (region, code), ii in positions.items():
        group = [nodes[i] for i in ii]
        item = {"region_id": region, "constituent": code, "node_start": ii[0], "node_stop": ii[-1] + 1,
                "stations": len(group), "exact_days": sum(n["daily_stop"] - n["daily_start"] for n in group),
                "observed_weeks": sum(n["weekly_stop"] - n["weekly_start"] for n in group),
                "candidate_target_weeks": sum(n["candidate_stop"] - n["candidate_start"] for n in group),
                "first_exact_day": iso(min(n["first_day"] for n in group)),
                "last_exact_day": iso(max(n["last_day"] for n in group)),
                "model_node_selection": "not_yet_applied"}
        for name in ("stations", "exact_days", "observed_weeks", "candidate_target_weeks"):
            require(item[name] == int(expected_regions[(region, code)][name]), "Regional count mismatch: " + name)
        catalog.append(item)
    totals = {name: sum(r[name] for r in catalog) for name in ("exact_days", "observed_weeks", "candidate_target_weeks")}
    for a, b in (("exact_days", "exact_daily_values"), ("observed_weeks", "observed_weekly_values"), ("candidate_target_weeks", "history_supported_target_cells")):
        require(totals[a] == summary[b], "Global reconciliation failed: " + a)
    require(len(catalog) == summary["region_constituent_pairs_with_exact_values"], "Panel count mismatch")
    annual = [{"region_id": k[0], "constituent": k[1], "year": k[2], **{f: v[f] for f in totals}}
              for k, v in sorted(per_year.items())]
    global_year = defaultdict(Counter)
    for k, v in per_year.items():
        global_year[(k[1], k[2])].update(v)
    require(nodes and catalog, "No reconstructed panels to index")
    write_csv(out / "node_index.csv", list(nodes[0]), nodes)
    write_csv(out / "panel_catalog.csv", list(catalog[0]), catalog)
    write_csv(out / "region_year_support.csv", ["region_id", "constituent", "year"] + list(totals), annual)
    write_csv(out / "constituent_year_support.csv", ["constituent", "year"] + list(totals),
              ({"constituent": k[0], "year": k[1], **{f: v[f] for f in totals}} for k, v in sorted(global_year.items())))
    dump(out / "source_arrays.json", arrays)
    for path, expected in sources.items():
        require(sha(path) == expected, "Input metadata changed while indexing")
    for part in arrays.values():
        for a in part.values():
            st = Path(a["path"]).stat()
            require((st.st_size, st.st_mtime_ns) == (a["bytes"], a["mtime_ns"]), "Source array changed while indexing")
    dump(out / "input_hashes.json", sources)
    output_files = ["node_index.csv", "panel_catalog.csv", "region_year_support.csv", "constituent_year_support.csv", "source_arrays.json", "input_hashes.json"]
    result = {"status": "regional_panel_index_complete", "version": VERSION, "ledger": str(ledger),
              "region_constituent_panels": len(catalog), "regions": len({r["region_id"] for r in catalog}),
              "station_constituent_nodes": len(nodes), **totals, "causal_reader_spot_checks": checks,
              "all_source_counts_reconciled": True, "source_arrays_copied": False,
              "calendar_truncated": False, "station_order": "station_id_index_only_not_model_order",
              "model_node_selection_applied": False, "model_tiling_applied": False,
              "connected_holdouts_constructed": False, "prior_exposure_checked": False,
              "training_validation_test_assigned": False, "normalization_fitted": False,
              "missing_values_imputed": False, "trend_operator_applied": False,
              "models_trained": False, "test_evaluation": False,
              "source_allowlist": summary["source_allowlist"], "source_permissions_approved": False,
              "formal_gate_approval": False,
              "next_step": "Lock common calendar and exposure/holdout roles; select training-supported nodes, order/tile them, then fit training-only transforms",
              "output_hashes": {name: sha(out / name) for name in output_files}}
    dump(out / "stage.json", {"status": "complete", "version": VERSION, "ledger": str(ledger)})
    dump(out / "summary.json", result)
    print("REGIONAL_PANEL_INDEX_COMPLETE", json.dumps(result), flush=True)


class PanelReader:
    """Read indexed station histories; output NaNs/masks, never fit-time defaults."""
    def __init__(self, run):
        self.run = Path(run)
        self.summary = load(self.run / "summary.json")
        require(self.summary["status"] == "regional_panel_index_complete", "Incomplete index")
        for name in ("source_arrays.json", "node_index.csv", "panel_catalog.csv"):
            require(sha(self.run / name) == self.summary["output_hashes"][name], "Changed panel index")
        self.arrays = load(self.run / "source_arrays.json")
        self.nodes = rows(self.run / "node_index.csv")
        self.panels = {(r["region_id"], r["constituent"]): r for r in rows(self.run / "panel_catalog.csv")}
        self.cache = {}

    def history(self, region, constituent, origin, station_indices=None):
        panel = self.panels[(region, constituent)]
        nodes = self.nodes[int(panel["node_start"]):int(panel["node_stop"])]
        by_id = {int(n["station_index"]): n for n in nodes}
        if station_indices is not None:
            ids = [int(i) for i in station_indices]
            require(len(ids) == len(set(ids)) and set(ids) <= set(by_id), "Unknown/duplicate requested node")
            nodes = [by_id[i] for i in ids]
        x, observed = np.full((len(nodes), 12), np.nan), np.zeros((len(nodes), 12), bool)
        ages, eligible = np.full(len(nodes), -1, dtype=np.int32), np.zeros(len(nodes), bool)
        for j, n in enumerate(nodes):
            key = n["partition"]
            info = self.arrays[key]["daily_exact.npy"]
            st = Path(info["path"]).stat()
            require((st.st_size, st.st_mtime_ns) == (info["bytes"], info["mtime_ns"]), "Source dependency changed")
            if key not in self.cache:
                require(sha(info["path"]) == info["sha256"], "Daily source hash mismatch")
                self.cache[key] = np.load(info["path"], mmap_mode="r", allow_pickle=False)
            d = self.cache[key][int(n["daily_start"]):int(n["daily_stop"])]
            raw, mask, age, ok = asof_history(d, int(origin))
            x[j], observed[j], eligible[j] = raw, mask, ok
            if age is not None:
                ages[j] = age
        return {"station_index": np.array([int(n["station_index"]) for n in nodes], dtype=np.int32),
                "raw_history": x, "observed_mask": observed, "newest_observation_age_days": ages,
                "origin_eligible": eligible, "model_ready": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit()
            and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")),
            "Run CLI inside a Slurm compute allocation")
    try:
        build(args.ledger, args.out)
    except Exception as exc:
        # Do not touch a pre-existing output on a duplicate invocation.
        print("PANEL_INDEX_FAILED:", repr(exc), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
