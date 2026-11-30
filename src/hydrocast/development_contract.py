"""Freeze development-only weekly calendar, reservations, nodes, tiles and transforms.

Consumes completed panel-index-v1 products, never the original observation CSV.
All nonreserved queries are DEVELOPMENT queries: prior work informed this project.
Legacy fold 4, unknown legacy membership and their metadata-linked closures are
reserved before selecting nodes or fitting transforms. No final-test authorization.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

VERSION = "development-contract-v1"
EPOCH = date(1970, 1, 1)
ANCHOR = (date(1980, 1, 7) - EPOCH).days
CORE = ["TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN"]
POLICY = {
    "calendar": "all bins covering the indexed exact-date extent; no random thinning",
    "train_fraction": "floor(8*K/10)", "validation_fraction": "floor(K/10)",
    "adaptation": "last floor(K/10) calendar bins inside training; overlapping by design",
    "minimum_station_bins": 24, "minimum_station_calendar_years": 2,
    "minimum_panel_stations": 5, "minimum_panel_cells": 256,
    "minimum_panel_origins": 26, "minimum_validation_cells": 20,
    "minimum_validation_origins": 4, "tile_limit": 256,
    "node_order": "latitude_ascending_longitude_ascending_station_id_geographic_not_topological",
    "unknown_legacy_membership": "reserve whole linked component",
    "query_interpretation": "development_only_not_independent_final_test",
    "scaler": "one min/max per selected region-constituent; training observed bins only",
    "fallback": "training station median, then training panel median; no query fitting",
    "source_permissions_approved": False,
}
ROLE = {0: "station_training_support_insufficient", 1: "global_and_regional_training",
        2: "development_validation", 3: "development_query", 4: "availability_boundary_purge",
        5: "protected_or_unknown_connected_reservation", 6: "panel_training_support_insufficient"}
WEEKLY = np.dtype([("station", "<i4"), ("week", "<i4"), ("value", "<f8"),
                   ("observed_days", "u1"), ("last_observed_day", "<i4"),
                   ("all_days_available_at", "<i4")])
CANDIDATE = np.dtype([("station", "<i4"), ("target_week", "<i4"), ("origin_day", "<i4"),
                     ("observed_history_bins", "u1"), ("newest_observation_age_days", "<i4")])
ASSIGNMENT = np.dtype([("role", "u1"), ("adaptation", "?"), ("tile", "<i4")])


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


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path, fields, data):
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def day(text):
    return (date.fromisoformat(text) - EPOCH).days


def iso(d):
    return (EPOCH + timedelta(days=int(d))).isoformat()


def week(d):
    return (int(d) - ANCHOR + 6) // 7


def calendar(catalog, as_of):
    first = min(day(r["first_exact_day"]) for r in catalog)
    last = max(day(r["last_exact_day"]) for r in catalog)
    w0, w1 = week(first), week(last)
    k = w1 - w0 + 1
    nt, nv = 8 * k // 10, k // 10
    require(nt > nv > 0, "Insufficient calendar duration")
    require(ANCHOR + 7 * w1 <= day(as_of), "Last calendar bin not yet complete as of source scan")
    last_train, last_val = w0 + nt - 1, w0 + nt + nv - 1
    return {"first_week": w0, "last_week": w1, "bins": k,
            "first_indexed_day": iso(first), "last_indexed_day": iso(last),
            "train_last_week": last_train, "validation_last_week": last_val,
            "adaptation_first_week": w0 + nt - nv,
            "training_labels_available_by": ANCHOR + 7 * last_train,
            "validation_labels_available_by": ANCHOR + 7 * last_val,
            "calendar_first_day": iso(ANCHOR + 7 * (w0 - 1) + 1),
            "calendar_last_day": iso(ANCHOR + 7 * w1),
            "training_target_end": iso(ANCHOR + 7 * last_train),
            "validation_target_start": iso(ANCHOR + 7 * last_train + 1),
            "validation_target_end": iso(ANCHOR + 7 * last_val),
            "development_query_start": iso(ANCHOR + 7 * last_val + 1),
            "adaptation_target_start": iso(ANCHOR + 7 * (w0 + nt - nv - 1) + 1),
            "proportions_are_calendar_bins_not_record_fractions": True,
            "endpoint_rule": "include whole bins containing earliest/latest indexed dates; unobserved days stay missing"}


def integer_id(value):
    text = str(value).strip()
    if text.lower() in ("", "none", "nan", "null", "na"):
        return None
    try:
        n = Decimal(text)
    except InvalidOperation:
        raise RuntimeError("Invalid metadata identifier: " + text)
    require(n.is_finite() and n == n.to_integral_value(), "Nonintegral metadata identifier")
    return str(int(n)) if n > 0 else None


def reserve_groups(stations, metadata, ids, fold, strict):
    n = len(stations)
    require(len(ids) == len(fold) == len(strict) == n, "Legacy map length mismatch")
    require(len(set(ids)) == n, "Duplicate legacy station IDs")
    require(np.any(np.asarray(fold) == 4), "Protected fold 4 missing from legacy map")
    lookup = {s: i for i, s in enumerate(ids)}
    require(set(lookup) == {r["station_id"] for r in stations}, "Legacy/current station identities differ")
    require(len(metadata) == n and len({r["wqms_id"] for r in metadata}) == n, "Metadata identities differ")
    meta = {r["wqms_id"]: r for r in metadata}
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

    keys, info = {}, []
    for i, r in enumerate(stations):
        require(int(r["station_index"]) == i and r["status"] == "matched_reference_hierarchy", "Station registry order/status differs")
        s = meta[r["station_id"]]
        require(integer_id(s["hydrobasin_level12"]) == integer_id(r["hydrobasin_level12"]), "Basin metadata disagree")
        j = lookup[r["station_id"]]
        f, c = int(fold[j]), int(strict[j])
        require(f in (-1, 0, 1, 2, 3, 4), "Unexpected strict fold")
        lat, lon = float(s["wqms_lat"]), float(s["wqms_lon"])
        require(math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180, "Invalid station coordinates")
        main = integer_id(r["main_bas"])
        tokens = [("region", r["region_id"]), ("location", (lat, lon))]
        if main:
            tokens.append(("main_basin", main))
        if c >= 0:
            tokens.append(("legacy_strict", c))
        for field in ("LINKNO", "merged_LINKNO"):
            value = integer_id(s[field])
            if value:
                tokens.append((field, value))
        for token in tokens:
            if token in keys:
                union(i, keys[token])
            else:
                keys[token] = i
        info.append({"station_index": i, "station_id": r["station_id"], "region_id": r["region_id"],
                     "strict_fold": f, "strict_component": c, "main_bas": main or "",
                     "latitude": lat, "longitude": lon,
                     "reservation_seed": f == 4 or f < 0 or c < 0 or main is None})
    roots = [find(i) for i in range(n)]
    reserved = {roots[i] for i, s in enumerate(info) if s["reservation_seed"]}
    for i, s in enumerate(info):
        s["exclusion_component"] = "component:%06d" % roots[i]
        s["reserved"] = roots[i] in reserved
    return info


def two_year_span(first_end, last_end):
    d = EPOCH + timedelta(days=int(first_end))
    try:
        limit = d.replace(year=d.year + 2)
    except ValueError:  # 29 February, two years later.
        limit = d.replace(year=d.year + 2, day=28)
    return int(last_end) >= (limit - EPOCH).days


def temporal_roles(candidates, weekly, cal):
    wk = candidates["target_week"]
    pos = np.searchsorted(weekly["week"], wk)
    require(np.all(pos < len(weekly)) and np.array_equal(weekly["week"][pos], wk), "Candidate target missing")
    require(np.all((wk >= cal["first_week"]) & (wk <= cal["last_week"])), "Candidate outside calendar")
    role = np.where(wk <= cal["train_last_week"], 1,
                    np.where(wk <= cal["validation_last_week"], 2, 3)).astype(np.uint8)
    release = weekly["all_days_available_at"][pos]
    role[(role == 1) & (release > cal["training_labels_available_by"])] = 4
    role[(role == 2) & (release > cal["validation_labels_available_by"])] = 4
    return role


def fit_mask(w, cal):
    return ((w["week"] <= cal["train_last_week"])
            & (w["all_days_available_at"] <= cal["training_labels_available_by"]))


def complete_raw(raw, median):
    """One station's as-of 12-bin history; carry <=2 original bins then median."""
    raw = np.asarray(raw, dtype=np.float64)
    require(raw.shape == (12,) and np.isfinite(median), "Invalid imputation input")
    require(not np.isinf(raw).any(), "Infinite history")
    output = raw.copy()
    last = None
    for i in range(12):
        if np.isfinite(raw[i]):
            last = i
        else:
            output[i] = raw[last] if last is not None and i - last <= 2 else median
    return output


def build(root, panel, out):
    root, panel, out = (Path(p).resolve() for p in (root, panel, out))
    require(out.parent == root / "results" and panel.parent == out.parent and not out.exists(), "Use a new PROJECT/results output")
    index = load(panel / "summary.json")
    require(index["status"] == "regional_panel_index_complete" and index["version"] == "regional-panel-index-v1"
            and index["all_source_counts_reconciled"], "Incomplete panel index")
    snapshots = {str(panel / "summary.json"): sha(panel / "summary.json"),
                 str(Path(__file__).resolve()): sha(__file__)}
    for name, expected in index["output_hashes"].items():
        require(Path(name).name == name and sha(panel / name) == expected, "Panel output changed: " + name)
        snapshots[str(panel / name)] = expected
    for path, expected in load(panel / "input_hashes.json").items():
        require(sha(path) == expected, "Indexed source metadata changed: " + path)
        snapshots[path] = expected
    ledger = Path(index["ledger"]).resolve()
    require(ledger.parent == out.parent, "Unexpected ledger directory")
    manifest = load(ledger / "manifest.json")
    require(sha(ledger / "station_regions.csv") == manifest["stations_sha256"], "Changed regional mapping")
    meta_path = root / "data/raw/full/yoda_original/original/wqms_site_info.csv"
    folds_path = root / "results/g1_split_feasibility_3124931/provisional_spatial_folds.npz"
    for p in (ledger / "manifest.json", ledger / "station_regions.csv", meta_path, folds_path):
        require(p.is_file(), "Required prior/provenance input missing: " + str(p))
        snapshots[str(p)] = sha(p)
    require(manifest["input_hashes"].get(str(meta_path)) == snapshots[str(meta_path)],
            "Original coordinate/reach metadata differ from ledger provenance")
    stations = rows(ledger / "station_regions.csv")
    with np.load(folds_path, allow_pickle=False) as f:
        ids = f["station_ids"]
        require(ids.dtype.kind in "SU", "Legacy station IDs must be safe strings, not objects")
        ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in ids]
        fold, strict = f["strict_fold"].copy(), f["strict_component"].copy()
        require(fold.dtype.kind in "iu" and strict.dtype.kind in "iu", "Legacy groups must be integers")
    geo = reserve_groups(stations, rows(meta_path), ids, fold, strict)
    catalog, nodes = rows(panel / "panel_catalog.csv"), rows(panel / "node_index.csv")
    cal = calendar(catalog, manifest["as_of_date"])
    sources = load(panel / "source_arrays.json")
    require(len(nodes) == index["station_constituent_nodes"], "Node count mismatch")
    bypart = defaultdict(list)
    for ni, node in enumerate(nodes):
        i = int(node["station_index"])
        require(node["station_id"] == geo[i]["station_id"] and node["region_id"] == geo[i]["region_id"], "Node identity mismatch")
        node["index_row"] = ni
        bypart[node["partition"]].append(node)
    out.mkdir()
    (out / "roles").mkdir()
    dump(out / "policy.json", POLICY)
    dump(out / "calendar.json", cal)
    csv_write(out / "station_exclusion_groups.csv", list(geo[0]), geo)
    print("CALENDAR_LOCKED", json.dumps(cal), flush=True)
    print("PROTECTED_RESERVATION", sum(g["reserved"] for g in geo), "/", len(geo), flush=True)
    support, stats, buffers = [], {}, {}
    masks, selected = {}, {}
    role_arrays = {}
    for key in sorted(sources, key=int):
        files = sources[key]
        arrays = {}
        for name, dtype in (("weekly_observed.npy", WEEKLY), ("candidate_windows.npy", CANDIDATE)):
            info = files[name]
            path = Path(info["path"])
            require(path.resolve().parent == ledger / "reduced" / ("%03d" % int(key)), "Unexpected shard path")
            require(sha(path) == info["sha256"], "Changed shard: " + str(path))
            snapshots[str(path)] = info["sha256"]
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            require(a.ndim == 1 and a.dtype == dtype and len(a) == info["rows"], "Unexpected array schema/count")
            arrays[name] = a
        w, c = arrays.values()
        assign = np.zeros(len(c), dtype=ASSIGNMENT)
        assign["tile"] = -1
        accounted = 0
        for node in bypart[key]:
            i = int(node["station_index"])
            lo, hi = int(node["candidate_start"]), int(node["candidate_stop"])
            wl, wh = int(node["weekly_start"]), int(node["weekly_stop"])
            require(0 <= lo <= hi <= len(c) and 0 <= wl < wh <= len(w), "Invalid node offsets")
            ws, cs = w[wl:wh], c[lo:hi]
            require(np.all(ws["station"] == i) and np.all(cs["station"] == i), "Misaligned node offsets")
            require(np.all(np.diff(ws["week"]) > 0), "Unordered weekly history")
            accounted += len(cs)
            keypanel = (node["region_id"], node["constituent"])
            target = stats.setdefault(keypanel, {"region_id": keypanel[0], "constituent": keypanel[1],
                "input_nodes": 0, "train_supported_nodes": 0, "training_cells": 0,
                "validation_cells": 0, "development_query_cells": 0, "adaptation_cells": 0})
            target["input_nodes"] += 1
            rec = {"region_id": keypanel[0], "constituent": keypanel[1], "station_index": i,
                   "station_id": node["station_id"], "node_index_row": node["index_row"],
                   "training_observed_bins": 0, "training_first_week": "", "training_last_week": "",
                   "eligible": False, "reason": "reserved", "training_median": ""}
            if geo[i]["reserved"]:
                assign["role"][lo:hi] = 5
                support.append(rec)
                continue
            training = ws[fit_mask(ws, cal)]
            rec["training_observed_bins"] = len(training)
            if len(training):
                rec["training_first_week"] = int(training["week"][0])
                rec["training_last_week"] = int(training["week"][-1])
            eligible = (len(training) >= 24 and two_year_span(
                ANCHOR + 7 * int(training["week"][0]), ANCHOR + 7 * int(training["week"][-1])))
            rec["eligible"], rec["reason"] = bool(eligible), "eligible" if eligible else "insufficient_training_bins_or_span"
            support.append(rec)
            if not eligible:
                continue
            require(np.isfinite(training["value"]).all(), "Nonfinite training values")
            role = temporal_roles(cs, ws, cal)
            adaptation = (role == 1) & (cs["target_week"] >= cal["adaptation_first_week"])
            assign["role"][lo:hi], assign["adaptation"][lo:hi] = role, adaptation
            rec["training_median"] = float(np.median(training["value"]))
            buffers.setdefault(keypanel, []).append(training["value"].copy())
            masks.setdefault(keypanel, {"training": set(), "validation": set()})
            masks[keypanel]["training"].update(map(int, cs["target_week"][role == 1]))
            masks[keypanel]["validation"].update(map(int, cs["target_week"][role == 2]))
            selected.setdefault(keypanel, []).append((node, rec))
            target["train_supported_nodes"] += 1
            for number, label in ((1, "training_cells"), (2, "validation_cells"), (3, "development_query_cells")):
                target[label] += int((role == number).sum())
            target["adaptation_cells"] += int(adaptation.sum())
        require(accounted == len(c), "Unaccounted candidate rows")
        role_arrays[key] = assign
        print("PARTITION_ROLES_READY", key, len(c), flush=True)
    tile_rows, selected_nodes, scalers = [], [], {}
    for pair in sorted(stats):
        s = stats[pair]
        m = masks.get(pair, {"training": set(), "validation": set()})
        s["training_origins"], s["validation_origins"] = len(m["training"]), len(m["validation"])
        s["training_eligible"] = s["train_supported_nodes"] >= 5 and s["training_cells"] >= 256 and s["training_origins"] >= 26
        s["validation_selection_feasible"] = s["validation_cells"] >= 20 and s["validation_origins"] >= 4
        s["adaptation_has_training_cells"] = s["adaptation_cells"] > 0
        s["s1_selection_feasible"] = bool(s["training_eligible"] and s["validation_selection_feasible"] and s["adaptation_has_training_cells"])
        group = selected.get(pair, [])
        if not s["training_eligible"]:
            for node, rec in group:
                a = role_arrays[node["partition"]][int(node["candidate_start"]):int(node["candidate_stop"])]
                a["role"] = 6
                a["adaptation"] = False
            continue
        values = np.concatenate(buffers[pair])
        lo, hi = float(values.min()), float(values.max())
        require(np.isfinite(hi - lo), "Unrepresentable training range")
        panel_id = pair[0] + "|" + pair[1]
        scalers[panel_id] = {"region_id": pair[0], "constituent": pair[1],
            "minimum": lo, "maximum": hi, "scale": hi - lo if hi > lo else 1.0,
            "constant_training_range": hi == lo, "training_panel_median": float(np.median(values)),
            "fitting_bins": len(values), "fit_available_by": cal["training_labels_available_by"]}
        group.sort(key=lambda nr: (geo[int(nr[0]["station_index"])]["latitude"],
                                  geo[int(nr[0]["station_index"])]["longitude"], nr[0]["station_id"]))
        for start in range(0, len(group), 256):
            group_tile = group[start:start+256]
            tile = len(tile_rows)
            ids_tile = [n["station_id"] for n, _ in group_tile]
            order_hash = hashlib.sha256(("\n".join(ids_tile)+"\n").encode()).hexdigest()
            tile_rows.append({"tile": tile, "region_id": pair[0], "constituent": pair[1],
                              "nodes": len(group_tile), "node_order_sha256": order_hash})
            for rank, (node, rec) in enumerate(group_tile):
                a = role_arrays[node["partition"]][int(node["candidate_start"]):int(node["candidate_stop"])]
                a["tile"] = tile
                selected_nodes.append({**rec, "tile": tile, "node_position": rank,
                    "node_order_sha256": order_hash, "scaler_id": panel_id})
        del buffers[pair]
    counts = Counter()
    role_hashes = {}
    adaptation_count = 0
    for key, a in role_arrays.items():
        require(np.all(~a["adaptation"] | (a["role"] == 1)), "Adaptation outside training")
        counts.update({ROLE[i]: int((a["role"] == i).sum()) for i in ROLE})
        adaptation_count += int(a["adaptation"].sum())
        name = "roles/%03d.npy" % int(key)
        with (out / name).open("xb") as f:
            np.save(f, a, allow_pickle=False)
        role_hashes[name] = sha(out / name)
    require(sum(counts.values()) == index["candidate_target_weeks"], "Candidate accounting mismatch")
    csv_write(out / "node_training_support.csv", list(support[0]), support)
    csv_write(out / "region_training_support.csv", list(next(iter(stats.values()))), (stats[k] for k in sorted(stats)))
    csv_write(out / "model_nodes.csv", list(selected_nodes[0]) if selected_nodes else list(support[0])+["tile","node_position","node_order_sha256","scaler_id"], selected_nodes)
    csv_write(out / "tiles.csv", ["tile", "region_id", "constituent", "nodes", "node_order_sha256"], tile_rows)
    csv_write(out / "candidate_role_counts.csv", ["role", "count"], ({"role": k, "count": counts[k]} for k in ROLE.values()))
    dump(out / "transforms.json", scalers)
    dump(out / "role_schema.json", {"roles": ROLE, "alignment": "each roles/<index>.npy aligns row-for-row with the unchanged candidate_windows.npy", "adaptation_is_subset_of_training": True})
    # Recheck metadata and byte-stat stability, without rewriting original inputs.
    for path, expected in snapshots.items():
        require(sha(path) == expected, "Input changed during contract construction: " + path)
    dump(out / "input_hashes.json", snapshots)
    outputs = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    outputs.update(role_hashes)
    result = {"status": "development_panel_contract_complete", "version": VERSION,
        "panel_index": str(panel), "ledger": str(ledger), "calendar": cal, "code_sha256": sha(__file__),
        "input_panels": len(stats), "input_candidate_cells": sum(counts.values()),
        "reserved_stations": sum(g["reserved"] for g in geo),
        "reservation_components": len({g["exclusion_component"] for g in geo if g["reserved"]}),
        "development_training_panels": len(scalers), "model_nodes": len(selected_nodes), "tiles": len(tile_rows),
        "s1_selection_feasible_panels": sum(s["s1_selection_feasible"] for s in stats.values()),
        "candidate_role_counts": dict(counts), "adaptation_training_cells": adaptation_count,
        "training_only_node_selection": True, "training_only_transforms": True,
        "legacy_fold4_reserved_with_metadata_closure": True,
        "reservation_links": ["region", "MAIN_BAS", "legacy_strict_component", "LINKNO", "merged_LINKNO", "exact_coordinates"],
        "cross_provider_duplicate_discovery_complete": False,
        "prior_exposure_policy": "all remaining queries developmental; no new final-test claim",
        "record_level_prior_exposure_audit_complete": False,
        "geographic_model_order_not_flow_routing": True,
        "raw_archive_rescanned": False, "source_arrays_copied": False,
        "no_calendar_truncation_or_random_thinning": True,
        "source_permissions_approved": False, "trend_operator_applied": False,
        "model_ready": False, "training_authorized": False, "models_trained": False,
        "final_test_assigned": False, "test_evaluation": False,
        "next_step": "review training/support counts, finish source-faithful trend/model implementation, then run development S1/S2/S3; reserve final assessment separately",
        "output_hashes": outputs}
    dump(out / "summary.json", result)
    print("DEVELOPMENT_PANEL_CONTRACT_COMPLETE", json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")),
            "Run in a Slurm compute allocation")
    build(a.root, a.panel, a.out)


if __name__ == "__main__":
    main()
