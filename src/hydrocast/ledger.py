"""Full-history exact daily/weekly core ledger; not training or final evaluation.

One raw CSV pass, deterministic constituent/station-bucket shards, then parallel
reduction. Preserve original strings and row lineage; never impute target values.
"""
import argparse
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

VERSION = "raw-exact-weekly-v1"
EPOCH = date(1970, 1, 1)
ANCHOR = (date(1980, 1, 7) - EPOCH).days
INVALID_DAY = -2147483648
RAW = ["wqms_id", "dates", "variable", "source", "raw_obs", "raw_unit",
       "limit_flag", "detection_limit"]
REASONS = {"unparsed_date": 1, "future_date": 2, "unknown_station": 4,
           "source_not_in_core_policy": 8, "unit_not_supported": 16,
           "nonexact_qualifier": 32, "nonfinite_raw_value": 64,
           "outside_published_physical_bounds": 128}
LEDGER = ["record_ordinal"] + RAW + ["constituent", "station_index", "day",
                                   "numeric_value", "reason_bits"]
DAILY = np.dtype([("station", "<i4"), ("day", "<i4"), ("available_day", "<i4"),
                  ("value", "<f8"), ("raw_rows", "<u4"), ("distinct_samples", "<u4")])
WEEKLY = np.dtype([("station", "<i4"), ("week", "<i4"), ("value", "<f8"),
                   ("observed_days", "u1"), ("last_observed_day", "<i4"),
                   ("all_days_available_at", "<i4")])
WINDOW = np.dtype([("station", "<i4"), ("target_week", "<i4"),
                   ("origin_day", "<i4"), ("observed_history_bins", "u1"),
                   ("newest_observation_age_days", "<i4")])


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_array(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, value, allow_pickle=False)
    os.replace(tmp, path)


@lru_cache(maxsize=200000)
def parse_day(text):
    text = str(text).strip()
    try:
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", text):
            d, m, y = map(int, text.split("/"))
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            y, m, d = map(int, text.split("-"))
        else:
            return INVALID_DAY
        return (date(y, m, d) - EPOCH).days
    except ValueError:
        return INVALID_DAY


def iso(day):
    return (EPOCH + timedelta(days=int(day))).isoformat()


def weeks(days):
    return (np.asarray(days, dtype=np.int64) - ANCHOR + 6) // 7


def member(z, basename):
    hits = [n for n in z.namelist() if Path(n).name == basename and not n.endswith("/")]
    require(len(hits) == 1 and ".." not in Path(hits[0]).parts, "Ambiguous/unsafe ZIP member: " + basename)
    return hits[0]


class HashReader(io.RawIOBase):
    def __init__(self, source):
        super().__init__()
        self.source, self.digest, self.nbytes = source, hashlib.sha256(), 0

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.source.read(len(buffer))
        buffer[:len(data)] = data
        self.digest.update(data)
        self.nbytes += len(data)
        return len(data)


def source_unchanged(source):
    path = Path(source["path"])
    st = path.stat()
    require(st.st_size == source["bytes"] and st.st_mtime_ns == source["mtime_ns"], "Raw archive changed")
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(source["member"])
        require(info.file_size == source["member_bytes"] and info.CRC == source["member_crc32"], "Raw member changed")


def check_config(cfg):
    require(cfg["schema_version"] == VERSION, "Unsupported configuration")
    require(cfg["start_date"] is None and cfg["end_date"] is None, "No calendar truncation allowed")
    require(cfg["reporting_delay_days"] == 7 and cfg["history_bins"] == 12, "Unexpected availability/history rule")
    require(cfg["min_observed_history_bins"] == 3 and cfg["max_observation_age_days"] == 28, "Unexpected history eligibility rule")
    require(cfg["week_anchor"] == "1980-01-07" and cfg["week_closed"] == "right", "Unexpected weekly convention")
    require(1 <= cfg["station_buckets"] <= 64 and cfg["chunk_rows"] > 0, "Invalid partition configuration")
    require(cfg["fit_or_score_models"] is False and cfg["source_permissions_approved"] is False, "This is data construction only")
    require(len(cfg["core_constituents"]) == len(set(cfg["core_constituents"])), "Duplicate constituents")


def initialize(root, history, regions, out, config):
    root, history, regions, out = [p.resolve() for p in (root, history, regions, out)]
    require(all(p.parent == root / "results" for p in (history, regions, out)), "Runs must be under PROJECT/results")
    require(out not in (history, regions) and not (out / "manifest.json").exists(), "Use a new run")
    cfg = load(config)
    check_config(cfg)
    hm, hs, rs = load(history / "manifest.json"), load(history / "scan.json"), load(regions / "summary.json")
    require(load(history / "summary.json")["status"] == "full_history_metadata_complete", "Incomplete history")
    require(rs["status"] == "regional_presence_complete" and rs["all_nonmissing_level12_ids_resolved"], "Incomplete regions")
    require(Path(rs["history_run"]).resolve() == history, "Region/history mismatch")
    source_unchanged(hm["source"])
    require(sha(history / "stations.csv") == hm["stations_sha256"], "Station metadata changed")
    require(sha(regions / "station_regions.csv") == rs["output_hashes"]["station_regions.csv"], "Region assignments changed")
    stations = csv_rows(history / "stations.csv")
    assigned = csv_rows(regions / "station_regions.csv")
    require(len(stations) == len(assigned), "Station count mismatch")
    for i, (s, r) in enumerate(zip(stations, assigned)):
        require(int(r["station_index"]) == i and s["station_id"] == r["station_id"], "Station ordering mismatch")
        require(r["status"] == "matched_reference_hierarchy" and r["region_id"], "Unmapped station")
    archive = hm["source"]["path"]
    with zipfile.ZipFile(archive) as z:
        vb = z.read(member(z, "wq_variable_list.csv"))
        variables = list(csv.DictReader(io.StringIO(vb.decode("utf-8-sig"))))
        with z.open(hm["source"]["member"]) as f:
            header = next(csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))
    require(set(RAW) <= set(header), "Raw numeric columns missing")
    policy = {}
    for code in cfg["core_constituents"]:
        selected = [r for r in variables if r["variable_code"].strip() == code]
        require(len(selected) == 1 and code in hm["codes"], "Variable registry mismatch: " + code)
        r = selected[0]
        low, high = float(r["plausible_min"]), float(r["plausible_max"])
        require(np.isfinite([low, high]).all() and low <= high and r["target_unit"].strip(), "Missing published unit/bounds: " + code)
        policy[code] = {"target_unit": r["target_unit"].strip(), "minimum": low, "maximum": high}
    for alias in cfg["unit_aliases"]:
        require(policy[alias["constituent"]]["target_unit"] == alias["target_unit"], "Previously reviewed alias target changed")
    (out / "variable_registry.csv").write_bytes(vb)
    (out / "station_regions.csv").write_bytes((regions / "station_regions.csv").read_bytes())
    files = [history / n for n in ("manifest.json", "scan.json", "summary.json", "stations.csv")]
    files += [regions / n for n in ("summary.json", "station_regions.csv")]
    inputs = {str(p): sha(p) for p in files}
    inputs.update(hm["metadata_hashes"])
    for p, expected in inputs.items():
        require(sha(p) == expected, "Input changed: " + p)
    for folder in ("raw", "reduced"):
        (out / folder).mkdir(exist_ok=True)
    dump(out / "manifest.json", {"version": VERSION, "root": str(root), "history_run": str(history),
        "regions_run": str(regions), "config": cfg, "policy": policy, "aliases": hm["aliases"],
        "source": hm["source"], "source_member_sha256": hs["source_member_sha256"],
        "history_counts": hs["counts"], "as_of_date": hm["as_of_date"], "input_hashes": inputs,
        "registry_sha256": hashlib.sha256(vb).hexdigest(), "stations_sha256": sha(out / "station_regions.csv"),
        "code_sha256": sha(Path(__file__)), "reason_bits": REASONS,
        "partitions": len(policy) * cfg["station_buckets"],
        "raw_ledger_record_id": "source_member_sha256 + ':' + 1-based CSV data-record ordinal (not physical line)",
        "source_permissions_approved": False, "test_evaluation": False, "training_authorized": False})
    print("WEEKLY_LEDGER_INPUTS_REGISTERED", len(policy), len(stations), flush=True)


def verify(out):
    m = load(out / "manifest.json")
    require(m["version"] == VERSION and m["code_sha256"] == sha(Path(__file__)), "Changed ledger code")
    require(sha(out / "station_regions.csv") == m["stations_sha256"], "Changed station regions")
    require(sha(out / "variable_registry.csv") == m["registry_sha256"], "Changed unit registry")
    for path, expected in m["input_hashes"].items():
        require(sha(path) == expected, "Changed input: " + path)
    source_unchanged(m["source"])
    return m


def classify(df, code, days, sites, m):
    cfg, p = m["config"], m["policy"][code]
    reasons = np.zeros(len(df), dtype=np.uint16)
    values = pd.to_numeric(df["raw_obs"].str.strip(), errors="coerce").to_numpy(dtype=np.float64)
    src, unit, flag = (df[k].str.strip() for k in ("source", "raw_unit", "limit_flag"))
    unit_ok = unit.eq(p["target_unit"]).to_numpy()
    for a in cfg["unit_aliases"]:
        if a["constituent"] == code:
            unit_ok |= (src.eq(a["source"]) & unit.eq(a["raw_unit"])).to_numpy()
    checks = {
        "unparsed_date": days == INVALID_DAY,
        "future_date": days > parse_day(m["as_of_date"]),
        "unknown_station": sites < 0,
        "source_not_in_core_policy": ~src.isin(cfg["source_allowlist"]).to_numpy(),
        "unit_not_supported": ~unit_ok,
        "nonexact_qualifier": ~flag.eq("").to_numpy(),
        "nonfinite_raw_value": ~np.isfinite(values),
        "outside_published_physical_bounds": np.isfinite(values) & ((values < p["minimum"]) | (values > p["maximum"]))
    }
    for name, failed in checks.items():
        reasons[failed] |= REASONS[name]
    return values, reasons


def scan(out):
    m = verify(out)
    if (out / "scan.json").exists():
        old = load(out / "scan.json")
        require(old["source_member_sha256"] == m["source_member_sha256"], "Stale raw scan")
        for part in old["partitions"]:
            require(sha(part["path"]) == part["sha256"], "Completed raw shard changed")
        require(sha(out / "core_metadata_quarantine.csv.gz") == old["metadata_quarantine_sha256"], "Quarantine changed")
        print("FULL_CORE_RAW_LEDGER_ALREADY_COMPLETE", flush=True)
        return
    cfg, codes = m["config"], m["config"]["core_constituents"]
    stations = csv_rows(out / "station_regions.csv")
    site_map = {r["station_id"]: i for i, r in enumerate(stations)}
    bucket_count = cfg["station_buckets"]
    paths = [out / "raw" / ("%03d.csv.gz" % i) for i in range(m["partitions"])]
    paths.append(out / "core_metadata_quarantine.csv.gz")
    handles = [gzip.open(p, "wt", encoding="utf-8", newline="", compresslevel=1) for p in paths]
    for h in handles:
        csv.writer(h).writerow(LEDGER)
    totals, qc = Counter(), Counter()
    zero_keys = ["raw_rows", "record_exact_candidates", "metadata_quarantined_rows", "partitioned_rows"] + list(REASONS)
    core_counts = {c: Counter({k: 0 for k in zero_keys}) for c in codes}
    partition_counts = np.zeros(m["partitions"], dtype=np.int64)
    as_of = parse_day(m["as_of_date"])
    try:
        with zipfile.ZipFile(m["source"]["path"]) as z:
            with z.open(m["source"]["member"]) as raw:
                hashed = HashReader(raw)
                with io.TextIOWrapper(io.BufferedReader(hashed), encoding="utf-8-sig", newline="") as text:
                    reader = pd.read_csv(text, usecols=RAW, dtype=str, keep_default_na=False,
                                         na_filter=False, chunksize=cfg["chunk_rows"])
                    for batch, df in enumerate(reader, 1):
                        start = totals["raw_rows"]
                        df["record_ordinal"] = np.arange(start + 1, start + 1 + len(df), dtype=np.int64)
                        totals["raw_rows"] += len(df)
                        idx, strings = pd.factorize(df["dates"].str.strip(), sort=False)
                        days = np.array([parse_day(v) for v in strings], dtype=np.int32)[idx]
                        sites = df["wqms_id"].str.strip().map(site_map).fillna(-1).to_numpy(dtype=np.int32)
                        code = df["variable"].str.strip().map(m["aliases"])
                        parsed, future = days != INVALID_DAY, days > as_of
                        metadata_ok = parsed & ~future & (sites >= 0) & code.notna().to_numpy()
                        totals["parseable_date_rows"] += int(parsed.sum())
                        totals["unparsed_date_rows"] += int((~parsed).sum())
                        totals["future_date_rows"] += int(future.sum())
                        totals["unknown_station_rows"] += int((sites < 0).sum())
                        totals["unknown_variable_rows"] += int(code.isna().sum())
                        totals["indexed_rows"] += int(metadata_ok.sum())
                        totals["quarantined_rows_union"] += int((~metadata_ok).sum())
                        for cidx, name in enumerate(codes):
                            use = code.eq(name).to_numpy()
                            if not use.any():
                                continue
                            sub = df.loc[use].copy()
                            dd, ss = days[use], sites[use]
                            values, reasons = classify(sub, name, dd, ss, m)
                            sub["constituent"], sub["station_index"], sub["day"] = name, ss, dd
                            sub["numeric_value"], sub["reason_bits"] = values, reasons
                            core_counts[name]["raw_rows"] += len(sub)
                            core_counts[name]["record_exact_candidates"] += int((reasons == 0).sum())
                            for reason, bit in REASONS.items():
                                core_counts[name][reason] += int(((reasons & bit) != 0).sum())
                            for key, n in sub.groupby(["source", "raw_unit", "limit_flag"], sort=False, dropna=False).size().items():
                                qc[(name, *key)] += int(n)
                            good_meta = (reasons & 7) == 0
                            rejected = sub.loc[~good_meta, LEDGER]
                            rejected.to_csv(handles[-1], index=False, header=False, float_format="%.17g")
                            core_counts[name]["metadata_quarantined_rows"] += len(rejected)
                            valid = sub.loc[good_meta]
                            core_counts[name]["partitioned_rows"] += len(valid)
                            for bucket, part in valid.groupby(valid["station_index"] % bucket_count, sort=False):
                                task = cidx * bucket_count + int(bucket)
                                part[LEDGER].to_csv(handles[task], index=False, header=False, float_format="%.17g")
                                partition_counts[task] += len(part)
                        if batch == 1 or batch % 10 == 0:
                            print("WEEKLY_RAW_SCAN_PROGRESS", totals["raw_rows"], flush=True)
                            dump(out / "progress.json", {"phase": "raw_scan", "raw_rows": totals["raw_rows"]})
                    require(text.read() == "", "Incomplete CSV consumption")
                    require(hashed.nbytes == m["source"]["member_bytes"], "Incomplete raw source byte count")
                    require(hashed.digest.hexdigest() == m["source_member_sha256"], "Raw source hash does not match completed history")
    finally:
        for h in handles:
            h.close()
    require(all(totals[k] == m["history_counts"].get(k, 0) for k in totals), "Raw metadata accounting differs from completed scan")
    require(sum(partition_counts) == sum(v["partitioned_rows"] for v in core_counts.values()), "Partition count mismatch")
    verify(out)
    parts = [{"index": i, "constituent": codes[i // bucket_count], "bucket": i % bucket_count,
              "path": str(p), "rows": int(partition_counts[i]), "sha256": sha(p)} for i, p in enumerate(paths[:-1])]
    write_csv(out / "core_source_unit_flags.csv", ["constituent", "source", "raw_unit", "limit_flag", "rows"],
              [dict(zip(["constituent", "source", "raw_unit", "limit_flag", "rows"], (*k, n))) for k, n in sorted(qc.items())])
    dump(out / "scan.json", {"counts": dict(totals), "core_counts": {k: dict(v) for k, v in core_counts.items()},
        "partitions": parts, "metadata_quarantine_sha256": sha(paths[-1]),
        "source_member_sha256": m["source_member_sha256"], "all_dates_scanned": True})
    print("FULL_CORE_RAW_LEDGER_COMPLETE", int(sum(partition_counts)), flush=True)


def reduce_frame(df, delay):
    """All raw rows of each station/day must be co-located before this call."""
    if df.empty:
        return np.empty(0, DAILY), pd.DataFrame(), pd.DataFrame(), {"raw_rows": 0, "days": 0, "rejected_days": 0, "exact_days": 0, "duplicate_rows_removed": 0, "distinct_samples": 0}
    for col in ("station_index", "day", "record_ordinal", "reason_bits"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.int64)
    df["numeric_value"] = pd.to_numeric(df["numeric_value"], errors="coerce")
    df = df.sort_values(["station_index", "day", "record_ordinal"], kind="mergesort").reset_index(drop=True)
    keys = ["station_index", "day"]
    group = df.groupby(keys, sort=True)
    df["day_ok"] = group["reason_bits"].transform("max").eq(0)
    df["row_ok"] = df["reason_bits"].eq(0)
    decision = group.agg(raw_rows=("record_ordinal", "size"),
                         eligible_rows=("row_ok", "sum"),
                         day_ok=("day_ok", "all")).reset_index()
    good = df.loc[df["day_ok"]].copy()
    require(np.isfinite(good["numeric_value"]).all(), "Exact candidate has nonfinite value")
    for col in ("source", "raw_unit", "limit_flag", "detection_limit"):
        good[col + "_key"] = good[col].str.strip()
    dedup = keys + ["source_key", "raw_unit_key", "numeric_value", "limit_flag_key", "detection_limit_key"]
    good["representative_record_ordinal"] = good.groupby(dedup, sort=False, dropna=False)["record_ordinal"].transform("min")
    lineage = good[["record_ordinal", "station_index", "day", "representative_record_ordinal"]].copy()
    unique = good.drop_duplicates(dedup, keep="first")
    ag = unique.groupby(keys, sort=True).agg(value=("numeric_value", "mean"), distinct_samples=("record_ordinal", "size")).reset_index()
    ag = ag.merge(decision[keys + ["raw_rows"]], on=keys, how="left", validate="one_to_one")
    require(np.isfinite(ag["value"]).all(), "Nonfinite daily aggregation")
    out = np.empty(len(ag), dtype=DAILY)
    for field, col in [("station", "station_index"), ("day", "day"), ("value", "value"), ("raw_rows", "raw_rows"), ("distinct_samples", "distinct_samples")]:
        out[field] = ag[col].to_numpy()
    out["available_day"] = out["day"] + delay
    stats = {"raw_rows": len(df), "days": len(decision), "rejected_days": int((~decision["day_ok"]).sum()),
             "exact_days": len(out), "duplicate_rows_removed": len(good) - len(unique), "distinct_samples": len(unique)}
    return out, decision, lineage, stats


def weekly_and_windows(daily, cfg):
    if not len(daily):
        return np.empty(0, WEEKLY), np.empty(0, WINDOW)
    f = pd.DataFrame.from_records(daily)
    f["week"] = weeks(f["day"].to_numpy())
    w = f.groupby(["station", "week"], sort=True).agg(value=("value", "mean"),
        observed_days=("day", "size"), last_observed_day=("day", "max"),
        all_days_available_at=("available_day", "max")).reset_index()
    require(np.all(w["observed_days"] <= 7), "Duplicate daily representatives")
    array = np.empty(len(w), dtype=WEEKLY)
    for name in array.dtype.names:
        array[name] = w[name].to_numpy()
    windows = []
    for station, part in w.groupby("station", sort=False):
        wk = part["week"].to_numpy()
        origin = ANCHOR + 7 * (wk - 1)
        # Fixed seven-day reporting delay: historical week k (immediately before
        # the target) is entirely unavailable; weeks <= k-1 are fully available.
        left = np.searchsorted(wk, wk - cfg["history_bins"], side="left")
        right = np.searchsorted(wk, wk - 2, side="right")
        count = right - left
        pos = np.maximum(right - 1, 0)
        age = origin - part["last_observed_day"].to_numpy()[pos]
        available = part["all_days_available_at"].to_numpy()[pos] <= origin
        ok = (count >= cfg["min_observed_history_bins"]) & (age <= cfg["max_observation_age_days"]) & (age >= 0) & available
        result = np.empty(int(ok.sum()), dtype=WINDOW)
        result["station"], result["target_week"], result["origin_day"] = int(station), wk[ok], origin[ok]
        result["observed_history_bins"], result["newest_observation_age_days"] = count[ok], age[ok]
        windows.append(result)
    return array, np.concatenate(windows) if windows else np.empty(0, WINDOW)


def reduce_partition(out, index):
    m = verify(out)
    scan_result = load(out / "scan.json")
    require(0 <= index < len(scan_result["partitions"]), "Invalid partition")
    part = scan_result["partitions"][index]
    folder = out / "reduced" / ("%03d" % index)
    folder.mkdir(exist_ok=True)
    if (folder / "summary.json").exists():
        old = load(folder / "summary.json")
        require(old["input_sha256"] == part["sha256"], "Stale reduction")
        require(sha(part["path"]) == part["sha256"], "Completed raw shard changed")
        for name, expected in old["output_hashes"].items():
            require(sha(folder / name) == expected, "Completed reduction changed")
        print("WEEKLY_LEDGER_PARTITION_ALREADY_COMPLETE", index, flush=True)
        return
    require(sha(part["path"]) == part["sha256"], "Raw ledger shard changed")
    df = pd.read_csv(part["path"], dtype=str, keep_default_na=False, na_filter=False)
    require(len(df) == part["rows"] and list(df.columns) == LEDGER, "Ledger schema/row mismatch")
    if len(df):
        s = pd.to_numeric(df["station_index"]).to_numpy()
        require(np.all(s % m["config"]["station_buckets"] == part["bucket"]), "Station partition violation")
        require(df["constituent"].eq(part["constituent"]).all(), "Constituent partition violation")
        # Recheck classifications from original strings instead of trusting cached bits.
        d = np.array([parse_day(x) for x in df["dates"]], dtype=np.int32)
        v, r = classify(df, part["constituent"], d, s, m)
        cached = pd.to_numeric(df["numeric_value"], errors="coerce").to_numpy(dtype=np.float64)
        require(np.allclose(v, cached, rtol=1e-14, atol=0, equal_nan=True), "Cached numeric value mismatch")
        require(np.array_equal(r, pd.to_numeric(df["reason_bits"]).to_numpy()), "Cached eligibility mismatch")
        require(np.array_equal(d, pd.to_numeric(df["day"]).to_numpy()), "Cached date mismatch")
    daily, decisions, lineage, stats = reduce_frame(df, m["config"]["reporting_delay_days"])
    if decisions.empty:
        decisions = pd.DataFrame(columns=["station_index", "day", "raw_rows", "eligible_rows", "day_ok"])
    if lineage.empty:
        lineage = pd.DataFrame(columns=["record_ordinal", "station_index", "day", "representative_record_ordinal"])
    decisions.to_csv(folder / "day_decisions.csv.gz", index=False, compression="gzip")
    lineage.to_csv(folder / "accepted_lineage.csv.gz", index=False, compression="gzip")
    weekly, windows = weekly_and_windows(daily, m["config"])
    save_array(folder / "daily_exact.npy", daily)
    save_array(folder / "weekly_observed.npy", weekly)
    save_array(folder / "candidate_windows.npy", windows)
    stations = csv_rows(out / "station_regions.csv")
    support = []
    daily_frame, weekly_frame = pd.DataFrame.from_records(daily), pd.DataFrame.from_records(weekly)
    n_windows = Counter(int(x) for x in windows["station"])
    dgroups = dict(tuple(daily_frame.groupby("station", sort=False))) if len(daily) else {}
    for sid, w in weekly_frame.groupby("station", sort=False):
        d = dgroups[sid]
        s = stations[int(sid)]
        support.append({"constituent": part["constituent"], "station_index": int(sid), "station_id": s["station_id"],
            "region_id": s["region_id"], "exact_days": len(d), "observed_weeks": len(w),
            "first_exact_day": iso(d["day"].min()), "last_exact_day": iso(d["day"].max()),
            "exact_days_before_1980": int((d["day"] < parse_day("1980-01-01")).sum()),
            "candidate_target_weeks": n_windows[int(sid)]})
    fields = ["constituent", "station_index", "station_id", "region_id", "exact_days", "observed_weeks", "first_exact_day", "last_exact_day", "exact_days_before_1980", "candidate_target_weeks"]
    write_csv(folder / "station_support.csv", fields, support)
    result = {"index": index, "constituent": part["constituent"], "bucket": part["bucket"],
        "input_sha256": part["sha256"], **stats, "stations": len(support), "observed_weeks": len(weekly),
        "candidate_target_weeks": len(windows), "training_eligibility_evaluated": False,
        "output_hashes": {p.name: sha(p) for p in folder.iterdir() if p.is_file() and not p.name.endswith(".tmp")}}
    dump(folder / "summary.json", result)
    print("WEEKLY_LEDGER_PARTITION_COMPLETE", index, part["constituent"], len(daily), len(weekly), flush=True)


def merge(out):
    m = verify(out)
    scan_result = load(out / "scan.json")
    totals, regions, supports = {}, {}, []
    for p in scan_result["partitions"]:
        folder = out / "reduced" / ("%03d" % p["index"])
        s = load(folder / "summary.json")
        require(s["input_sha256"] == p["sha256"] and s["index"] == p["index"], "Partition identity mismatch")
        require(s["raw_rows"] == p["rows"] and s["exact_days"] + s["rejected_days"] == s["days"], "Daily accounting mismatch")
        for name, expected in s["output_hashes"].items():
            require(sha(folder / name) == expected, "Derived output changed")
        t = totals.setdefault(p["constituent"], Counter())
        for key in ("raw_rows", "days", "rejected_days", "exact_days", "duplicate_rows_removed", "distinct_samples", "stations", "observed_weeks", "candidate_target_weeks"):
            t[key] += s[key]
        seen = set()
        for row in csv_rows(folder / "station_support.csv"):
            require(int(row["station_index"]) not in seen, "Duplicate station in support")
            seen.add(int(row["station_index"]))
            sregion = row["region_id"]
            key = sregion, row["constituent"]
            a = regions.setdefault(key, {"region_id": key[0], "constituent": key[1], "stations": 0,
                "exact_days": 0, "observed_weeks": 0, "candidate_target_weeks": 0,
                "exact_days_before_1980": 0, "first_exact_day": row["first_exact_day"], "last_exact_day": row["last_exact_day"]})
            a["stations"] += 1
            for k in ("exact_days", "observed_weeks", "candidate_target_weeks", "exact_days_before_1980"):
                a[k] += int(row[k])
            a["first_exact_day"] = min(a["first_exact_day"], row["first_exact_day"])
            a["last_exact_day"] = max(a["last_exact_day"], row["last_exact_day"])
        require(len(seen) == s["stations"], "Support count mismatch")
    for code, t in totals.items():
        raw = scan_result["core_counts"][code]
        require(t["raw_rows"] == raw["partitioned_rows"], "Constituent raw count mismatch")
        require(raw["raw_rows"] == raw["partitioned_rows"] + raw["metadata_quarantined_rows"], "Quarantine accounting mismatch")
        selected = [v for (r, c), v in regions.items() if c == code]
        for key in ("stations", "exact_days", "observed_weeks", "candidate_target_weeks"):
            require(sum(v[key] for v in selected) == t[key], "Regional reconciliation: " + key)
        supports.append({"constituent": code, "all_raw_core_rows": raw["raw_rows"],
            "metadata_quarantined_rows": raw["metadata_quarantined_rows"], **dict(t),
            "regions_with_exact_values": len(selected),
            "first_exact_day": min((v["first_exact_day"] for v in selected), default=""),
            "last_exact_day": max((v["last_exact_day"] for v in selected), default="")})
    write_csv(out / "core_reconstruction.csv", list(supports[0]), supports)
    region_fields = ["region_id", "constituent", "stations", "exact_days", "observed_weeks", "candidate_target_weeks", "exact_days_before_1980", "first_exact_day", "last_exact_day"]
    write_csv(out / "region_weekly_support.csv", region_fields, [regions[k] for k in sorted(regions)])
    status = {"status": "raw_exact_weekly_core_complete", "version": VERSION,
        "core_constituents": m["config"]["core_constituents"], "partitions": len(scan_result["partitions"]),
        "raw_source_rows_scanned": scan_result["counts"]["raw_rows"],
        "core_raw_records": sum(v["raw_rows"] for v in scan_result["core_counts"].values()),
        "exact_daily_values": sum(t["exact_days"] for t in totals.values()),
        "observed_weekly_values": sum(t["observed_weeks"] for t in totals.values()),
        "history_supported_target_cells": sum(t["candidate_target_weeks"] for t in totals.values()),
        "region_constituent_pairs_with_exact_values": len(regions),
        "no_calendar_cutoff_or_sampling": True, "date_quarantine_unchanged": True,
        "all_registered_constituents_reconstructed": False, "source_allowlist": m["config"]["source_allowlist"],
        "source_permissions_approved": False, "publisher_IQR_or_ROS_used": False,
        "duplicate_definition": m["config"]["duplicate_policy"], "cross_provider_duplicates_resolved": False,
        "daily_values_preserved_for_asof_loading": True, "weekly_labels_imputed": False,
        "numeric_values_loaded_for_reconstruction": True, "protected_labels_scored": False,
        "training_validation_test_assigned": False, "training_eligibility_evaluated": False,
        "normalization_fitted": False, "new_training": False, "test_evaluation": False,
        "formal_gate_approval": False,
        "next_step": "Freeze exposure-aware calendar/connected holdouts, select training-supported nodes, and construct tiled panel loaders",
        "output_hashes": {n: sha(out / n) for n in ("core_reconstruction.csv", "region_weekly_support.csv")}}
    dump(out / "summary.json", status)
    print("RAW_EXACT_WEEKLY_CORE_COMPLETE", json.dumps(status), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["initialize", "scan", "reduce", "merge"])
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--project-root", type=Path)
    p.add_argument("--history-run", type=Path)
    p.add_argument("--regions-run", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--index", type=int)
    a = p.parse_args(argv)
    try:
        require(a.run.is_dir(), "Missing output run directory")
        if a.action == "initialize":
            require(all(v is not None for v in (a.project_root, a.history_run, a.regions_run, a.config)), "Missing initialization inputs")
            initialize(a.project_root, a.history_run, a.regions_run, a.run, a.config)
        elif a.action == "scan":
            scan(a.run)
        elif a.action == "reduce":
            require(a.index is not None, "Missing task index")
            reduce_partition(a.run, a.index)
        else:
            merge(a.run)
        failure = a.run / ("failure_%s_%s.json" % (a.action, a.index))
        if failure.exists():
            failure.unlink()  # Only this run/action's obsolete failure marker.
    except Exception as exc:
        if a.run.is_dir():
            dump(a.run / ("failure_%s_%s.json" % (a.action, a.index)), {"error": repr(exc), "models_fitted": False})
        raise


if __name__ == "__main__":
    main()
