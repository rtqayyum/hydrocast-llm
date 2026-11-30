"""Full-history metadata census; no observation values, fitting, or test scoring.

Read the original auxiliary CSV once, then summarize per constituent in parallel.
Date coverage includes all parseable dates; calendar binning has no 1980 cutoff.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import io
import json
import csv
import os
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

VERSION = "history-v1"
PAIR = np.dtype([("station", "<i4"), ("day", "<i4")])
EPOCH = date(1970, 1, 1)
ANCHOR = (date(1980, 1, 7) - EPOCH).days
COLUMNS = ["wqms_id", "dates", "variable", "source", "limit_flag", "raw_unit"]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def write_csv(path, fields, rows):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iso(day):
    return (EPOCH + timedelta(days=int(day))).isoformat()


@lru_cache(maxsize=200000)
def parse_day(text):
    """Explicit day-first slash dates or ISO dates; no fuzzy parsing/rollover."""
    text = text.strip()
    try:
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", text):
            d, m, y = map(int, text.split("/"))
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            y, m, d = map(int, text.split("-"))
        else:
            return None
        return (date(y, m, d) - EPOCH).days
    except ValueError:
        return None


def week_index(days):
    """Right-closed bins ending Monday; negative indices retain pre-1980 history."""
    return (np.asarray(days, dtype=np.int64) - ANCHOR + 6) // 7


def member(z, basename):
    hits = [n for n in z.namelist() if Path(n).name == basename and not n.endswith("/")]
    require(len(hits) == 1, "Expected one archive member: " + basename)
    require(".." not in Path(hits[0]).parts, "Unsafe member path")
    return hits[0]


def signature(archive, basename):
    stat = archive.stat()
    with zipfile.ZipFile(archive) as z:
        name = member(z, basename)
        info = z.getinfo(name)
    return {"path": str(archive), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "member": name, "member_bytes": info.file_size, "member_crc32": info.CRC}


class HashReader(io.RawIOBase):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.stream.read(len(buffer))
        buffer[:len(data)] = data
        self.digest.update(data)
        self.bytes_read += len(data)
        return len(data)


def positive_id(text):
    from decimal import Decimal, InvalidOperation
    try:
        x = Decimal(text.strip())
        return str(int(x)) if x.is_finite() and x > 0 and x == int(x) else ""
    except (InvalidOperation, ValueError, OverflowError):
        return ""


def initialize(root, out, config_path):
    root, out = root.resolve(), out.resolve()
    require(root in out.parents and out.parent == root / "results", "Run must be inside PROJECT/results")
    require(not (out / "manifest.json").exists(), "Existing manifest: use its scan/coverage/merge commands")
    cfg = load(config_path)
    require(cfg["start_date"] is None and cfg["end_date"] is None, "This census must not truncate history")
    raw = (root / cfg["raw_directory"]).resolve()
    require(root in raw.parents, "Raw directory must be project-local")
    archive = raw / "auxiliary.zip"
    stations_path = raw / "wqms_site_info.csv"
    registry_path = raw / "Caravan-Qual_zarr_variables.csv"
    for p in (archive, stations_path, registry_path):
        require(p.is_file(), "Missing input: " + str(p))
    with registry_path.open(encoding="utf-8-sig", newline="") as f:
        codes = sorted({r["variable"].strip() for r in csv.DictReader(f) if r["category"].strip() == "water_quality"})
    require(len(codes) == cfg["expected_constituents"], "Unexpected variable registry; review before proceeding")
    with zipfile.ZipFile(archive) as z:
        with z.open(member(z, "wq_variable_list.csv")) as stream:
            variables = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))
        with z.open(member(z, "combined_wqms_dataset.csv")) as stream:
            header = next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))
    require(set(COLUMNS) <= set(header), "Raw CSV schema differs from reviewed source")
    alias_sets = defaultdict(set)
    for r in variables:
        code = r["variable_code"].strip()
        if code in codes:
            for v in (code, r["variable"].strip()):
                if v:
                    alias_sets[v].add(code)
    for code in codes:
        alias_sets[code].add(code)
    aliases = {a: next(iter(v)) for a, v in alias_sets.items() if len(v) == 1}
    for code in codes:
        require(aliases.get(code) == code, "Ambiguous variable code: " + code)
    with stations_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        require("wqms_id" in fields, "Missing station identities")
        # Only direct, explicitly named basin fields. Never infer a parent by digits.
        nodes = [{"station_id": r["wqms_id"].strip(),
                  "hydrobasin_level12": positive_id(r.get("hydrobasin_level12", "")),
                  "hydrobasin_level4": positive_id(r.get("hydrobasin_level4", ""))}
                 for r in reader]
    require(nodes and all(r["station_id"] for r in nodes), "Empty station catalog or IDs")
    require(len({r["station_id"] for r in nodes}) == len(nodes), "Duplicate station IDs")
    write_csv(out / "stations.csv", list(nodes[0]), nodes)
    (out / "observations").mkdir(exist_ok=True)
    (out / "coverage").mkdir(exist_ok=True)
    manifest = {"version": VERSION, "root": str(root), "created_utc": datetime.now(timezone.utc).isoformat(),
                "as_of_date": date.today().isoformat(),
                "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__}, "config": cfg, "codes": codes, "aliases": aliases,
                "ambiguous_aliases": {a: sorted(v) for a, v in alias_sets.items() if len(v) != 1},
                "source": signature(archive, "combined_wqms_dataset.csv"),
                "metadata_hashes": {str(p): sha(p) for p in (stations_path, registry_path)},
                "stations_sha256": sha(out / "stations.csv"), "station_columns": fields,
                "code_sha256": sha(Path(__file__)), "config_sha256": sha(config_path),
                "level4_direct_metadata_stations": sum(bool(r["hydrobasin_level4"]) for r in nodes),
                "region_map_verified": False, "target_values_loaded": False, "model_training_authorized": False}
    dump(out / "manifest.json", manifest)
    print("HISTORY_INPUTS_REGISTERED", len(nodes), len(codes), flush=True)


def verify(out):
    m = load(out / "manifest.json")
    require(m["code_sha256"] == sha(Path(__file__)), "Code changed since initialization")
    require(m["stations_sha256"] == sha(out / "stations.csv"), "Station catalog changed")
    require(m["source"] == signature(Path(m["source"]["path"]), "combined_wqms_dataset.csv"), "Source archive changed")
    for p, expected in m["metadata_hashes"].items():
        require(sha(p) == expected, "Source metadata changed: " + p)
    return m


def scan(out):
    m = verify(out)
    if (out / "scan.json").is_file():
        print("HISTORY_SCAN_ALREADY_COMPLETE", flush=True)
        return
    stations = pd.read_csv(out / "stations.csv", dtype=str, keep_default_na=False)
    station_ids = stations["station_id"].tolist()
    station_map = {s: i for i, s in enumerate(station_ids)}
    code_map = {c: i for i, c in enumerate(m["codes"])}
    counts, years, qc = Counter(), Counter(), Counter()
    bad_examples, unknown_sites, unknown_variables = Counter(), Counter(), Counter()
    by_code = [Counter() for _ in m["codes"]]
    first, last = None, None
    as_of = parse_day(m["as_of_date"])
    paths = [out / "observations" / ("%03d.bin" % i) for i in range(len(by_code))]
    files = [p.open("wb") for p in paths]  # Only this new run's derived files, never raw data.
    try:
        with zipfile.ZipFile(m["source"]["path"]) as z:
            with z.open(m["source"]["member"]) as stream:
                hashed = HashReader(stream)
                with io.TextIOWrapper(io.BufferedReader(hashed), encoding="utf-8-sig", newline="") as text:
                    reader = pd.read_csv(text, usecols=COLUMNS, dtype=str, keep_default_na=False,
                                         na_filter=False, chunksize=m["config"]["chunk_rows"])
                    for batch, df in enumerate(reader, 1):
                        for col in COLUMNS:
                            df[col] = df[col].str.strip()
                        counts["raw_rows"] += len(df)
                        idx, unique = pd.factorize(df["dates"], sort=False)
                        lookup = np.array([parse_day(str(v)) if parse_day(str(v)) is not None else -2147483648
                                           for v in unique], dtype=np.int64)
                        days = lookup[idx]
                        valid_date = days != -2147483648
                        future = valid_date & (days > as_of)
                        c = df["variable"].map(m["aliases"]).map(code_map).fillna(-1).to_numpy(dtype=np.int32)
                        s = df["wqms_id"].map(station_map).fillna(-1).to_numpy(dtype=np.int32)
                        selected = valid_date & ~future & (c >= 0) & (s >= 0)
                        counts["parseable_date_rows"] += int(valid_date.sum())
                        counts["unparsed_date_rows"] += int((~valid_date).sum())
                        counts["future_date_rows"] += int(future.sum())
                        counts["unknown_station_rows"] += int((s < 0).sum())
                        counts["unknown_variable_rows"] += int((c < 0).sum())
                        counts["indexed_rows"] += int(selected.sum())
                        counts["quarantined_rows_union"] += int((~selected).sum())
                        for counter, series in ((bad_examples, df.loc[~valid_date, "dates"]),
                                                (unknown_sites, df.loc[s < 0, "wqms_id"]),
                                                (unknown_variables, df.loc[c < 0, "variable"])):
                            for key, n in series.value_counts().items():
                                if key in counter or len(counter) < 100:
                                    counter[str(key)] += int(n)
                        if valid_date.any():
                            low, high = int(days[valid_date].min()), int(days[valid_date].max())
                            first = low if first is None else min(first, low)
                            last = high if last is None else max(last, high)
                            yr = np.array([int(v[:4]) for v in map(iso, np.unique(days[valid_date]))])
                            d_unique, d_counts = np.unique(days[valid_date], return_counts=True)
                            for y, n in zip(yr, d_counts):
                                years[int(y)] += int(n)
                        for (name, provider, unit, flag), n in df.groupby(
                                ["variable", "source", "raw_unit", "limit_flag"], dropna=False, sort=False).size().items():
                            code = m["aliases"].get(name, "UNMAPPED:" + name)
                            qc[(code, provider, unit, flag)] += int(n)
                        for cid in np.unique(c[selected]):
                            use = selected & (c == cid)
                            arr = np.empty(int(use.sum()), dtype=PAIR)
                            arr["station"], arr["day"] = s[use], days[use]
                            arr.tofile(files[int(cid)])
                            by_code[int(cid)]["indexed_rows"] += len(arr)
                        if batch == 1 or batch % 10 == 0:
                            dump(out / "progress.json", {"phase": "scan", "batches": batch, **dict(counts)})
                            print("HISTORY_SCAN_PROGRESS", json.dumps(dict(counts)), flush=True)
                    # Ensure the ZIP member reaches EOF so CRC validation and streaming SHA cover it all.
                    require(text.read() == "", "CSV parser did not consume the complete member")
                    member_hash = hashed.digest.hexdigest()
                    require(hashed.bytes_read == m["source"]["member_bytes"], "Incomplete source member read")
    finally:
        for f in files:
            f.close()
    verify(out)
    require(counts["raw_rows"] > 0 and counts["indexed_rows"] > 0, "No usable metadata rows")
    require(counts["raw_rows"] == counts["indexed_rows"] + counts["quarantined_rows_union"], "Count mismatch")
    write_csv(out / "raw_year_counts.csv", ["year", "parseable_raw_rows"],
              [{"year": y, "parseable_raw_rows": n} for y, n in sorted(years.items())])
    write_csv(out / "source_unit_flags.csv", ["constituent", "source", "raw_unit", "limit_flag", "rows"],
              [dict(zip(["constituent", "source", "raw_unit", "limit_flag", "rows"], (*key, n)))
               for key, n in sorted(qc.items())])
    shards = [{"code": c, "path": str(p), "rows": by_code[i]["indexed_rows"], "sha256": sha(p)}
              for i, (c, p) in enumerate(zip(m["codes"], paths))]
    result = {"counts": dict(counts), "first_parseable_raw_date": iso(first), "last_parseable_raw_date": iso(last),
              "source_member_sha256": member_hash, "shards": shards,
              "invalid_date_examples_capped": dict(bad_examples), "unknown_station_examples_capped": dict(unknown_sites),
              "unknown_variable_examples_capped": dict(unknown_variables),
              "all_raw_flags_included": True, "numeric_observations_loaded": False,
              "forecast_eligibility_verified": False, "date_truncation_applied": False}
    dump(out / "scan.json", result)
    print("FULL_HISTORY_SCAN_COMPLETE", counts["raw_rows"], result["first_parseable_raw_date"],
          result["last_parseable_raw_date"], flush=True)


def coverage(out, index):
    m = verify(out)
    scan_result = load(out / "scan.json")
    require(0 <= index < len(m["codes"]), "Invalid constituent index")
    shard = scan_result["shards"][index]
    folder = out / "coverage" / ("%03d" % index)
    folder.mkdir(exist_ok=True)
    if (folder / "summary.json").is_file():
        old = load(folder / "summary.json")
        require(old["input_sha256"] == shard["sha256"], "Stale coverage result")
        for name, expected in old["output_hashes"].items():
            require(sha(folder / name) == expected, "Coverage output changed")
        print("HISTORY_COVERAGE_ALREADY_COMPLETE", shard["code"], flush=True)
        return
    require(sha(shard["path"]) == shard["sha256"], "Changed metadata shard")
    pairs = np.fromfile(shard["path"], dtype=PAIR)
    require(len(pairs) == shard["rows"], "Truncated metadata shard")
    days = np.unique(pairs)  # Deduplicate presence only; this does not harmonize values/replicates.
    sites = pd.read_csv(out / "stations.csv", dtype=str, keep_default_na=False).to_dict("records")
    weeks = days.copy()
    weeks["day"] = week_index(days["day"])
    weeks = np.unique(weeks)
    np.save(folder / "station_week_presence.npy", weeks, allow_pickle=False)
    station_rows = []
    if len(days):
        ids, starts, lengths = np.unique(days["station"], return_index=True, return_counts=True)
        wi, ws, wn = np.unique(weeks["station"], return_index=True, return_counts=True)
        require(np.array_equal(ids, wi), "Week/station mismatch")
        for site, start, length, wstart, wlength in zip(ids, starts, lengths, ws, wn):
            dd = days["day"][start:start + length]
            ww = weeks["day"][wstart:wstart + wlength]
            station_rows.append({"station_index": int(site), **sites[int(site)], "constituent": shard["code"],
                                 "first_raw_date": iso(dd[0]), "last_raw_date": iso(dd[-1]),
                                 "distinct_raw_days": int(length), "occupied_weeks": int(wlength),
                                 "calendar_weeks_between_first_last": int(ww[-1] - ww[0] + 1),
                                 "weekly_presence_fraction": float(wlength / (ww[-1] - ww[0] + 1)),
                                 "raw_days_before_1980": int((dd < parse_day("1980-01-01")).sum())})
    fields = ["station_index", "station_id", "hydrobasin_level12", "hydrobasin_level4", "constituent",
              "first_raw_date", "last_raw_date", "distinct_raw_days", "occupied_weeks",
              "calendar_weeks_between_first_last", "weekly_presence_fraction", "raw_days_before_1980"]
    write_csv(folder / "station_support.csv", fields, station_rows)
    indexed_years = Counter()
    if len(pairs):
        unique_days, n = np.unique(pairs["day"], return_counts=True)
        for day, count in zip(unique_days, n):
            indexed_years[int(iso(day)[:4])] += int(count)
    write_csv(folder / "year_counts.csv", ["constituent", "year", "indexed_raw_rows"],
              [{"constituent": shard["code"], "year": y, "indexed_raw_rows": n}
               for y, n in sorted(indexed_years.items())])
    result = {"constituent": shard["code"], "indexed_raw_rows": len(pairs), "stations": len(station_rows),
              "first_indexed_date": iso(pairs["day"].min()) if len(pairs) else None,
              "last_indexed_date": iso(pairs["day"].max()) if len(pairs) else None,
              "distinct_station_days": len(days), "occupied_station_weeks": len(weeks),
              "indexed_rows_before_1980": int((pairs["day"] < parse_day("1980-01-01")).sum()),
              "input_sha256": shard["sha256"], "forecast_eligibility_verified": False,
              "output_hashes": {n: sha(folder / n) for n in ("station_support.csv", "year_counts.csv", "station_week_presence.npy")}}
    dump(folder / "summary.json", result)
    print("HISTORY_COVERAGE_COMPLETE", json.dumps(result), flush=True)


def merge(out):
    m = verify(out)
    scanned = load(out / "scan.json")
    results = []
    for i, shard in enumerate(scanned["shards"]):
        folder = out / "coverage" / ("%03d" % i)
        r = load(folder / "summary.json")
        require(r["input_sha256"] == shard["sha256"] and r["constituent"] == shard["code"], "Shard identity mismatch")
        for name, expected in r["output_hashes"].items():
            require(sha(folder / name) == expected, "Coverage artifact changed")
        results.append(r)
    require(sum(r["indexed_raw_rows"] for r in results) == scanned["counts"]["indexed_rows"], "Constituent reconciliation failed")
    fields = ["constituent", "indexed_raw_rows", "stations", "first_indexed_date", "last_indexed_date",
              "distinct_station_days", "occupied_station_weeks", "indexed_rows_before_1980"]
    write_csv(out / "constituent_history.csv", fields, [{f: r[f] for f in fields} for r in results])
    # Observation-presence summaries use only direct metadata fields, not inferred regional parents.
    for level in (12, 4):
        key = "hydrobasin_level%d" % level
        totals = {}
        for i, result in enumerate(results):
            with (out / "coverage" / ("%03d" % i) / "station_support.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    basin = row[key]
                    if not basin:
                        continue
                    ident = basin, row["constituent"]
                    item = totals.setdefault(ident, {"metadata_basin_id": basin, "level": level,
                        "constituent": row["constituent"], "stations": 0, "occupied_station_weeks": 0,
                        "first_raw_date": row["first_raw_date"], "last_raw_date": row["last_raw_date"]})
                    item["stations"] += 1
                    item["occupied_station_weeks"] += int(row["occupied_weeks"])
                    item["first_raw_date"] = min(item["first_raw_date"], row["first_raw_date"])
                    item["last_raw_date"] = max(item["last_raw_date"], row["last_raw_date"])
        write_csv(out / ("basin_level%d_presence.csv" % level),
                  ["metadata_basin_id", "level", "constituent", "stations", "occupied_station_weeks", "first_raw_date", "last_raw_date"],
                  [totals[k] for k in sorted(totals)])
    summary = {"status": "full_history_metadata_complete", "version": VERSION,
               "first_parseable_raw_date": scanned["first_parseable_raw_date"],
               "last_parseable_raw_date": scanned["last_parseable_raw_date"],
               "counts": scanned["counts"], "constituents": len(results),
               "source_member_sha256": scanned["source_member_sha256"],
               "start_cutoff": None, "end_cutoff": None,
               "future_dates_quarantined_as_of": m["as_of_date"],
               "quarantine_present": scanned["counts"]["quarantined_rows_union"] > 0,
               "level4_direct_metadata_stations": m["level4_direct_metadata_stations"],
               "region_map_verified": False, "raw_exact_values_reconstructed": False,
               "weekly_counts_are_observation_presence_only": True,
               "numeric_observations_loaded": False, "new_predictions_generated": False,
               "test_evaluation": False, "formal_gate_approval": False,
               "next_step": "verify basin-parent map and build raw-exact ledger before defining training eligibility"}
    dump(out / "summary.json", summary)
    lines = ["# Full-history metadata census", "", "Status: full_history_metadata_complete", "",
             "Raw parseable date range: %s to %s" % (summary["first_parseable_raw_date"], summary["last_parseable_raw_date"]),
             "", "No 1980/1992 start cutoff and no 5%/20% sample were applied.",
             "", "Weekly counts include all raw qualifiers and duplicate presence has only been collapsed by date.",
             "They are NOT exact-observation eligibility, train/validation/test splits, or forecast performance.",
             "Level-4 regions remain unverified; no parent IDs were invented.", "",
             "## Counts", "", "```json", json.dumps(summary, indent=2), "```", "",
             "## Constituent history", "", "| Constituent | Raw rows | Stations | From | To | Pre-1980 rows |",
             "|---|---:|---:|---|---|---:|"]
    for r in results:
        lines.append("| {constituent} | {indexed_raw_rows} | {stations} | {first_indexed_date} | {last_indexed_date} | {indexed_rows_before_1980} |".format(**r))
    (out / "HISTORY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("FULL_HISTORY_METADATA_COMPLETE", json.dumps(summary), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["initialize", "scan", "coverage", "merge"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--project-root", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--index", type=int)
    a = p.parse_args(argv)
    a.run = a.run.resolve()
    try:
        if a.action == "initialize":
            require(a.project_root is not None and a.config is not None, "initialize needs --project-root and --config")
            initialize(a.project_root, a.run, a.config)
        elif a.action == "scan":
            scan(a.run)
        elif a.action == "coverage":
            require(a.index is not None, "coverage needs --index")
            coverage(a.run, a.index)
        else:
            merge(a.run)
    except Exception as exc:
        if a.run.is_dir():
            dump(a.run / ("failure_%s_%s.json" % (a.action, a.index)),
                 {"action": a.action, "index": a.index, "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
