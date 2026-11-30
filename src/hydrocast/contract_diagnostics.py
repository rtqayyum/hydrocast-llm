"""Count-only diagnosis of development-contract exclusions; never revise assignments.

Replays metadata-link closure in a declared cumulative order, distinguishes real
fold-4 seed components from unknown-only seed components, and reports calendar
capacity before station/panel support and availability purging. No concentration
arrays, transforms, predictions, model fitting, or final-test release are read or
written. Counterfactual graph stages are diagnostics, not approved split policies.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

VERSION = "contract-diagnostics-v1"
ANCHOR = (date(1980, 1, 7) - date(1970, 1, 1)).days
CANDIDATE = np.dtype([("station", "<i4"), ("target_week", "<i4"),
    ("origin_day", "<i4"), ("observed_history_bins", "u1"),
    ("newest_observation_age_days", "<i4")])
BANDS = {0: "currently_nonreserved", 1: "component_contains_explicit_fold4",
         2: "component_seeded_only_by_unknown_metadata"}


def require(ok, text):
    if not ok:
        raise RuntimeError(text)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def write_csv(path, data):
    require(bool(data), "Empty diagnostic table")
    with Path(path).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def dump(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def boolean(value):
    require(value in ("True", "False"), "Invalid CSV boolean: " + str(value))
    return value == "True"


def positive(value):
    text = str(value).strip()
    if text.lower() in ("", "none", "nan", "null", "na"):
        return None
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise RuntimeError("Invalid metadata identifier: " + text) from exc
    require(number.is_finite() and number == number.to_integral_value(), "Nonintegral metadata identifier")
    return str(int(number)) if number > 0 else None


def annotate(stations):
    masks = []
    for i, r in enumerate(stations):
        require(int(r["station_index"]) == i, "Station order mismatch")
        f, c = int(r["strict_fold"]), int(r["strict_component"])
        require(f in (-1, 0, 1, 2, 3, 4), "Unexpected legacy fold")
        bits = (1 if f == 4 else 0) | (2 if f < 0 else 0) | (4 if c < 0 else 0)
        bits |= 8 if positive(r["main_bas"]) is None else 0
        require(boolean(r["reservation_seed"]) == bool(bits), "Seed rule does not reproduce contract")
        masks.append(bits)
    require(len({r["station_id"] for r in stations}) == len(stations), "Duplicate station IDs")
    return np.asarray(masks, dtype=np.uint8)


def closure_report(stations, metadata, weights):
    """Order-dependent cumulative attribution; all final memberships must match."""
    n = len(stations)
    seeds = annotate(stations)
    require(weights.shape == (n,) and np.all(weights >= 0), "Invalid candidate weights")
    require(set(metadata) == {r["station_id"] for r in stations}, "Metadata identities differ")
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    def tokens(r, stage):
        if stage == "location_and_reaches":
            lat, lon = float(r["latitude"]), float(r["longitude"])
            require(math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90
                    and -180 <= lon <= 180, "Invalid coordinates")
            yield ("location", lat, lon)
            for field in ("LINKNO", "merged_LINKNO"):
                key = positive(metadata[r["station_id"]][field])
                if key is not None:
                    yield (field, key)
        elif stage == "plus_legacy_strict":
            key = int(r["strict_component"])
            if key >= 0:
                yield ("strict", key)
        elif stage == "plus_main_basin":
            key = positive(r["main_bas"])
            if key is not None:
                yield ("main", key)
        elif stage == "plus_region_current_rule":
            require(bool(r["region_id"]), "Missing region")
            yield ("region", r["region_id"])

    table = []
    for stage in ("direct_seed_only", "location_and_reaches", "plus_legacy_strict",
                  "plus_main_basin", "plus_region_current_rule"):
        seen = {}
        if stage != "direct_seed_only":
            for i, r in enumerate(stations):
                for token in tokens(r, stage):
                    if token in seen:
                        union(i, seen[token])
                    else:
                        seen[token] = i
        roots = np.asarray([find(i) for i in range(n)], dtype=np.int64)
        folded = np.zeros(n, dtype=np.uint8)
        np.bitwise_or.at(folded, roots, seeds)
        has_fold4 = (folded[roots] & 1) != 0
        unknown_only = (~has_fold4) & (folded[roots] != 0)
        band = np.where(has_fold4, 1, np.where(unknown_only, 2, 0)).astype(np.uint8)
        row = {"stage": stage, "components": len(np.unique(roots)),
               "largest_component_stations": int(np.bincount(roots).max())}
        for value, name in BANDS.items():
            hit = band == value
            row[name + "_stations"] = int(hit.sum())
            row[name + "_cells"] = int(weights[hit].sum())
        row["total_candidate_cells"] = int(weights.sum())
        table.append(row)
    require(all(r["exclusion_component"] == "component:%06d" % roots[i]
                for i, r in enumerate(stations)), "Final closure differs from saved components")
    require(np.array_equal(band != 0, [boolean(r["reserved"]) for r in stations]),
            "Final closure differs from saved reservation mask")
    return table, band, seeds


def temporal_bands(candidates, cal, proposed=False):
    """Target timing only. No station eligibility or label-availability inference."""
    wk = candidates["target_week"].astype(np.int64)
    if not proposed:
        return np.where(wk <= cal["train_last_week"], 0,
                        np.where(wk <= cal["validation_last_week"], 1, 2))
    end = ANCHOR + 7 * wk
    start = end - 6
    train_end = (date(2014, 12, 31) - date(1970, 1, 1)).days
    val_end = (date(2019, 12, 31) - date(1970, 1, 1)).days
    result = np.full(len(wk), 3, dtype=np.int8)
    result[end <= train_end] = 0
    result[(start > train_end) & (end <= val_end)] = 1
    result[start > val_end] = 2
    return result


def run(contract, out):
    contract, out = Path(contract).resolve(), Path(out).resolve()
    require(contract.is_dir() and out.parent == contract.parent and not out.exists(),
            "Use a new sibling results directory")
    snapshots = {}

    def checked(path, expected=None):
        path = Path(path)
        actual = sha(path)
        require(expected is None or actual == expected, "Input checksum changed: " + str(path))
        snapshots[str(path)] = actual
        return path

    summary = load(checked(contract / "summary.json"))
    require(summary["status"] == "development_panel_contract_complete" and
            summary["version"] == "development-contract-v1", "Unsupported contract")
    require(not summary["models_trained"] and not summary["test_evaluation"], "Unexpected evaluated contract")
    for name in ("station_exclusion_groups.csv", "calendar.json", "candidate_role_counts.csv", "input_hashes.json"):
        checked(contract / name, summary["output_hashes"][name])
    prior_hashes = load(contract / "input_hashes.json")
    panel = Path(summary["panel_index"]).resolve()
    checked(panel / "summary.json", prior_hashes[str(panel / "summary.json")])
    index = load(panel / "summary.json")
    require(index["status"] == "regional_panel_index_complete", "Incomplete panel index")
    for name in ("node_index.csv", "source_arrays.json"):
        checked(panel / name, index["output_hashes"][name])
    root = contract.parent.parent
    meta_path = root / "data/raw/full/yoda_original/original/wqms_site_info.csv"
    checked(meta_path, prior_hashes[str(meta_path)])
    metadata = {}
    for row in rows(meta_path):
        require(row["wqms_id"] not in metadata, "Duplicate metadata station")
        metadata[row["wqms_id"]] = {k: row[k] for k in ("LINKNO", "merged_LINKNO")}
    stations = list(rows(contract / "station_exclusion_groups.csv"))
    weights = np.zeros(len(stations), dtype=np.int64)
    seen_nodes = set()
    for row in rows(panel / "node_index.csv"):
        sid = int(row["station_index"])
        require(0 <= sid < len(stations) and row["station_id"] == stations[sid]["station_id"], "Node identity mismatch")
        key = (row["constituent"], sid)
        require(key not in seen_nodes, "Duplicate station/constituent node")
        seen_nodes.add(key)
        a, b = int(row["candidate_start"]), int(row["candidate_stop"])
        require(0 <= a <= b, "Invalid candidate offsets")
        weights[sid] += b - a
    require(int(weights.sum()) == summary["input_candidate_cells"] == index["candidate_target_weeks"],
            "Candidate totals differ")
    stages, band, seeds = closure_report(stations, metadata, weights)
    print("RESERVATION_CLOSURE_REPRODUCED", int((band != 0).sum()), flush=True)
    saved = {r["role"]: int(r["count"]) for r in rows(contract / "candidate_role_counts.csv")}
    require(saved == summary["candidate_role_counts"] and sum(saved.values()) == int(weights.sum()), "Role totals differ")
    require(int(weights[band != 0].sum()) == saved["protected_or_unknown_connected_reservation"],
            "Reserved candidate count differs")
    require(int((band != 0).sum()) == summary["reserved_stations"], "Reserved station count differs")
    seed_table = []
    names = ((1, "explicit_fold4"), (2, "unknown_fold"), (4, "unknown_strict_component"), (8, "missing_main_basin"))
    for bit, name in names:
        mask = (seeds & bit) != 0
        seed_table.append({"seed_type": name, "stations": int(mask.sum()),
                           "candidate_cells_at_seed_stations": int(weights[mask].sum()),
                           "categories_overlap": True})
    reasons = []
    for value, name in BANDS.items():
        hit = band == value
        reasons.append({"reservation_category": name, "stations": int(hit.sum()),
                        "candidate_cells": int(weights[hit].sum()),
                        "candidate_pct": 100.0 * int(weights[hit].sum()) / max(1, int(weights.sum()))})
    components = defaultdict(lambda: Counter())
    for i, r in enumerate(stations):
        item = components[r["exclusion_component"]]
        item["stations"] += 1
        item["candidate_cells"] += int(weights[i])
        for bit, name in names:
            item[name + "_seeds"] += int(bool(seeds[i] & bit))
        item["category"] = BANDS[int(band[i])]
    component_rows = [{"component": k, **dict(v)} for k, v in sorted(
        components.items(), key=lambda kv: (-kv[1]["candidate_cells"], kv[0]))]
    counts, loaded_weights = Counter(), np.zeros(len(stations), dtype=np.int64)
    cal = load(contract / "calendar.json")
    arrays = load(panel / "source_arrays.json")
    for key in sorted(arrays, key=int):
        info = arrays[key]["candidate_windows.npy"]
        path = checked(info["path"], info["sha256"])
        a = np.load(path, allow_pickle=False, mmap_mode="r")
        require(a.ndim == 1 and a.dtype == CANDIDATE and len(a) == info["rows"], "Candidate schema/count changed")
        require(np.all((a["station"] >= 0) & (a["station"] < len(stations))), "Candidate station outside registry")
        require(np.all(a["origin_day"] == ANCHOR + 7 * (a["target_week"].astype(np.int64) - 1)), "Candidate issuance mismatch")
        loaded_weights += np.bincount(a["station"], minlength=len(stations))
        for proposed in (False, True):
            rr = temporal_bands(a, cal, proposed)
            joint = band[a["station"]].astype(np.int64) * 4 + rr
            nn = np.bincount(joint, minlength=12)
            for k, count in enumerate(nn):
                counts[(proposed, k // 4, k % 4)] += int(count)
    require(np.array_equal(weights, loaded_weights), "Per-station candidate totals differ from index")
    labels = ("training_period", "validation_period", "development_query_period", "straddles_calendar_boundary")
    calendar_rows = []
    for proposed in (False, True):
        name = "proposal_fixed_2014_2019_NOT_APPLIED" if proposed else "current_full_calendar_80_10_10"
        for category in range(3):
            record = {"calendar": name, "reservation_category": BANDS[category]}
            record.update({labels[i]: counts[(proposed, category, i)] for i in range(4)})
            calendar_rows.append(record)
        require(sum(counts[(proposed, b, t)] for b in range(3) for t in range(4)) == int(weights.sum()),
                "Calendar accounting mismatch")
    # Verify every accessed input remains unchanged before producing a result.
    for path, wanted in snapshots.items():
        require(sha(path) == wanted, "Input changed during diagnosis: " + path)
    out.mkdir(mode=0o700)
    for name, table in (("seed_counts.csv", seed_table), ("reservation_attribution.csv", reasons),
                        ("reservation_link_stages.csv", stages), ("reservation_components.csv", component_rows),
                        ("calendar_capacity.csv", calendar_rows)):
        write_csv(out / name, table)
    dump(out / "input_hashes.json", snapshots)
    result = {"status": "contract_diagnostics_complete", "version": VERSION,
              "contract": str(contract), "candidate_cells": int(weights.sum()),
              "reserved_cells": int(weights[band != 0].sum()),
              "reserved_percent": 100.0 * int(weights[band != 0].sum()) / max(1, int(weights.sum())),
              "final_closure_and_saved_counts_reproduced": True,
              "attribution": reasons, "calendar_capacity": calendar_rows,
              "graph_stage_attribution_is_order_dependent": True,
              "calendar_counts_before_node_panel_and_availability_filters": True,
              "fixed_calendar_is_unapplied_proposal": True,
              "protected_records_released": False, "split_assignments_changed": False,
              "measurement_arrays_opened": False, "transforms_opened_or_fitted": False,
              "original_observation_archive_opened": False,
              "models_trained": False, "predictions_generated": False, "test_evaluation": False,
              "inputs_modified": False,
              "output_hashes": {p.name: sha(p) for p in out.iterdir()}}
    dump(out / "summary.json", result)
    print("CONTRACT_DIAGNOSTICS_COMPLETE", json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")), "Run CLI on a Slurm compute node")
    run(a.contract, a.out)


if __name__ == "__main__":
    main()
