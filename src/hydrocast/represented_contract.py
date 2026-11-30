"""Amendment A1: fixed-calendar development with main-basin protection.

Preserve fold 4 and location/reach/legacy-component/MAIN_BAS closure. A coarse
Pfaf4 panel is a model container, not an additional connectivity edge. No raw
reconstruction, independent-test assignment, authorization, or model training.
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

import numpy as np

VERSION = "development-contract-v2-mainbasin-fixedcalendar"
AMENDMENT = "A1_MAINBASIN_FIXED_CALENDAR"
EPOCH = date(1970, 1, 1)
ANCHOR = (date(1980, 1, 7) - EPOCH).days
CORE = ["TEMP", "EC", "pH", "DO", "NO3N", "NO2N", "TP", "TRP", "TSS", "TN"]
LINKS = ["exact_coordinates", "LINKNO", "merged_LINKNO", "legacy_strict_component", "MAIN_BAS"]
ROLE = {0: "station_training_support_insufficient", 1: "global_and_regional_training",
        2: "development_validation", 3: "development_query", 4: "calendar_or_availability_purge",
        5: "protected_or_unknown_connected_reservation", 6: "panel_training_support_insufficient"}
WEEKLY = np.dtype([("station", "<i4"), ("week", "<i4"), ("value", "<f8"),
                   ("observed_days", "u1"), ("last_observed_day", "<i4"), ("all_days_available_at", "<i4")])
CANDIDATE = np.dtype([("station", "<i4"), ("target_week", "<i4"), ("origin_day", "<i4"),
                     ("observed_history_bins", "u1"), ("newest_observation_age_days", "<i4")])
ASSIGNMENT = np.dtype([("role", "u1"), ("adaptation", "?"), ("tile", "<i4")])
POLICY = {"amendment": AMENDMENT, "training_end": "2014-12-31", "validation_end": "2019-12-31",
          "adaptation_start": "2010-01-01", "calendar_start_cutoff": None,
          "cross_boundary_week_policy": "purge_not_split_or_relabel",
          "adaptation": "full weeks within 2010-2014; subset of global training, not an unseen-region experiment",
          "reservation_links": LINKS, "region_is_reservation_edge": False,
          "unknown_membership_policy": "reserve_connected_component",
          "minimum_station_bins": 24, "minimum_station_span_years": 2,
          "minimum_panel_stations": 5, "minimum_panel_cells": 256, "minimum_panel_origins": 26,
          "minimum_validation_cells": 20, "minimum_validation_origins": 4, "tile_limit": 256,
          "node_order": "latitude_longitude_station_id_not_flow_routing",
          "scaler": "selected_panel_training_observed_minmax_no_future_clipping",
          "fallback": "training_station_median_then_training_panel_median",
          "query_interpretation": "development_only_due_to_prior_exposure",
          "source_permissions_approved": False}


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


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def table(path, fields, records):
    with Path(path).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def day(s):
    return (date.fromisoformat(s) - EPOCH).days


def iso(d):
    return (EPOCH + timedelta(days=int(d))).isoformat()


def integer_id(s):
    if str(s).strip().lower() in ("", "none", "nan", "null", "na"):
        return None
    try:
        v = Decimal(str(s).strip())
    except InvalidOperation as e:
        raise RuntimeError("Invalid metadata identifier") from e
    require(v.is_finite() and v == v.to_integral_value(), "Nonintegral metadata identifier")
    return str(int(v)) if v > 0 else None


def boolean(s):
    require(s in ("True", "False"), "Unexpected boolean")
    return s == "True"


def calendar(catalog, as_of):
    first = min(day(r["first_exact_day"]) for r in catalog)
    last = max(day(r["last_exact_day"]) for r in catalog)
    first_week, last_week = (first - ANCHOR + 6) // 7, (last - ANCHOR + 6) // 7
    te, ve, ad = (day(POLICY[k]) for k in ("training_end", "validation_end", "adaptation_start"))
    require(first <= te < ve < last and ANCHOR + 7 * last_week <= day(as_of), "Calendar extent incompatible with A1")
    return {"first_week": first_week, "last_week": last_week, "bins": last_week - first_week + 1,
            "first_indexed_day": iso(first), "last_indexed_day": iso(last),
            "training_target_end": iso(te), "validation_target_start": iso(te + 1),
            "validation_target_end": iso(ve), "development_query_start": iso(ve + 1),
            "adaptation_target_start": iso(ad), "adaptation_target_end": iso(te),
            "training_labels_available_by": te, "validation_labels_available_by": ve,
            "train_last_week": (te - ANCHOR) // 7, "validation_last_week": (ve - ANCHOR) // 7,
            "adaptation_first_week": (ad + 6 - ANCHOR + 6) // 7,
            "split_is_fixed_calendar_not_80_10_10": True, "no_lower_date_cutoff": True,
            "boundary_straddling_weeks_purged": True,
            "unobserved_days_remain_missing": True}


def station_groups(stations, metadata, ids, fold, strict):
    n = len(stations)
    require(len(ids) == len(fold) == len(strict) == n and len(set(ids)) == n, "Legacy identity length/duplicates")
    require(set(ids) == {r["station_id"] for r in stations}, "Legacy station set mismatch")
    require(len(metadata) == n and len({r["wqms_id"] for r in metadata}) == n, "Metadata identities differ")
    require(np.any(np.asarray(fold) == 4), "No protected fold 4")
    lookup, meta = {v: j for j, v in enumerate(ids)}, {r["wqms_id"]: r for r in metadata}
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keys, info = {}, []
    for i, s in enumerate(stations):
        require(int(s["station_index"]) == i and s["status"] == "matched_reference_hierarchy", "Station order/status")
        m = meta[s["station_id"]]
        require(integer_id(m["hydrobasin_level12"]) == integer_id(s["hydrobasin_level12"]), "Basin identifiers differ")
        f, c = int(fold[lookup[s["station_id"]]]), int(strict[lookup[s["station_id"]]])
        require(f in (-1, 0, 1, 2, 3, 4), "Unknown fold code")
        lat, lon = float(m["wqms_lat"]), float(m["wqms_lon"])
        require(math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180, "Invalid coordinates")
        main = integer_id(s["main_bas"])
        tokens = [("location", lat, lon)]  # Deliberately no region edge.
        if main:
            tokens.append(("main", main))
        if c >= 0:
            tokens.append(("strict", c))
        for field in ("LINKNO", "merged_LINKNO"):
            v = integer_id(m[field])
            if v is not None:
                tokens.append((field, v))
        for token in tokens:
            if token in keys:
                a, b = find(i), find(keys[token])
                parent[max(a, b)] = min(a, b)
            else:
                keys[token] = i
        info.append({"station_index": i, "station_id": s["station_id"], "region_id": s["region_id"],
                     "strict_fold": f, "strict_component": c, "main_bas": main or "",
                     "latitude": lat, "longitude": lon,
                     "reservation_seed": f == 4 or f < 0 or c < 0 or main is None})
    roots = [find(i) for i in range(n)]
    protected = {roots[i] for i, r in enumerate(info) if r["reservation_seed"]}
    for i, r in enumerate(info):
        r["exclusion_component"] = "component:%06d" % roots[i]
        r["reserved"] = roots[i] in protected
    # Explicit seed and component invariants, independently of aggregate counts.
    require(all(r["reserved"] for r in info if r["reservation_seed"]), "Reservation seed released")
    return info


def temporal_roles(c, w, cal):
    wk = c["target_week"].astype(np.int64)
    pos = np.searchsorted(w["week"], wk)
    require(np.all(pos < len(w)) and np.array_equal(w["week"][pos], wk), "Missing candidate target")
    require(np.all((wk >= cal["first_week"]) & (wk <= cal["last_week"])), "Candidate outside calendar")
    end, te, ve = ANCHOR + 7 * wk, cal["training_labels_available_by"], cal["validation_labels_available_by"]
    start = end - 6
    role = np.full(len(c), 4, dtype=np.uint8)
    role[end <= te] = 1
    role[(start > te) & (end <= ve)] = 2
    role[start > ve] = 3
    release = w["all_days_available_at"][pos]
    role[(role == 1) & (release > te)] = 4
    role[(role == 2) & (release > ve)] = 4
    return role


def fit_mask(w, cal):
    cutoff = cal["training_labels_available_by"]
    return ((ANCHOR + 7 * w["week"].astype(np.int64) <= cutoff) & (w["all_days_available_at"] <= cutoff))


def two_year_span(first, last):
    start = EPOCH + timedelta(days=int(first))
    try:
        after = start.replace(year=start.year + 2)
    except ValueError:
        after = start.replace(year=start.year + 2, day=28)
    return int(last) >= (after - EPOCH).days


def build(root, panel, previous, diagnostic, out):
    root, panel, previous, diagnostic, out = [Path(p).resolve() for p in (root, panel, previous, diagnostic, out)]
    require(not out.exists() and all(p.parent == root / "results" for p in (panel, previous, diagnostic, out)), "Use new sibling PROJECT/results output")
    hashes = {}

    def checked(path, expected=None):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), "Missing/unexpected linked input: " + str(path))
        actual = sha(path)
        require(expected is None or expected == actual, "Input checksum differs: " + str(path))
        hashes[str(path)] = actual
        return path

    old = load(checked(previous / "summary.json"))
    dg = load(checked(diagnostic / "summary.json"))
    require(old["version"] == "development-contract-v1" and old["status"] == "development_panel_contract_complete", "Unexpected previous contract")
    require(dg["status"] == "contract_diagnostics_complete" and Path(dg["contract"]).resolve() == previous
            and dg["final_closure_and_saved_counts_reproduced"], "Unverified diagnostic")
    require(not old["models_trained"] and not old["test_evaluation"], "Prior contract used for modeling")
    checked(diagnostic / "input_hashes.json", dg["output_hashes"]["input_hashes.json"])
    proof = load(diagnostic / "input_hashes.json")
    require(proof[str(previous / "summary.json")] == hashes[str(previous / "summary.json")], "Diagnostic is for a different contract")
    checked(diagnostic / "reservation_link_stages.csv", dg["output_hashes"]["reservation_link_stages.csv"])
    stages = {r["stage"]: r for r in rows(diagnostic / "reservation_link_stages.csv")}
    expected = stages["plus_main_basin"]
    require(Path(old["panel_index"]).resolve() == panel, "Wrong panel index")
    index = load(checked(panel / "summary.json", proof[str(panel / "summary.json")]))
    require(index["status"] == "regional_panel_index_complete" and index["all_source_counts_reconciled"], "Incomplete index")
    for name, h in index["output_hashes"].items():
        require(Path(name).name == name, "Unsafe index filename")
        checked(panel / name, h)
    checked(previous / "station_exclusion_groups.csv", old["output_hashes"]["station_exclusion_groups.csv"])
    checked(previous / "input_hashes.json", old["output_hashes"]["input_hashes.json"])
    prior_inputs = load(previous / "input_hashes.json")
    ledger = Path(index["ledger"]).resolve()
    require(ledger.parent == out.parent, "Unexpected ledger")
    manifest = load(checked(ledger / "manifest.json", prior_inputs[str(ledger / "manifest.json")]))
    checked(ledger / "station_regions.csv", manifest["stations_sha256"])
    meta_path = root / "data/raw/full/yoda_original/original/wqms_site_info.csv"
    folds_path = root / "results/g1_split_feasibility_3124931/provisional_spatial_folds.npz"
    for p in (meta_path, folds_path):
        checked(p, prior_inputs[str(p)])
    with np.load(folds_path, allow_pickle=False) as f:
        require(f["station_ids"].dtype.kind in "SU" and f["strict_fold"].dtype.kind in "iu"
                and f["strict_component"].dtype.kind in "iu", "Legacy array schema")
        ids = [v.decode() if isinstance(v, bytes) else str(v) for v in f["station_ids"]]
        fold, strict = f["strict_fold"].copy(), f["strict_component"].copy()
    geo = station_groups(rows(ledger / "station_regions.csv"), rows(meta_path), ids, fold, strict)
    old_geo = rows(previous / "station_exclusion_groups.csv")
    require(len(old_geo) == len(geo), "Station count changed")
    for new, prior in zip(geo, old_geo):
        require(new["station_id"] == prior["station_id"] and new["strict_fold"] == int(prior["strict_fold"]), "Station identity/fold changed")
        require(not new["reserved"] or boolean(prior["reserved"]), "Unexpected new reservation")
        require(new["reservation_seed"] == boolean(prior["reservation_seed"]), "Reservation seeds changed")
    nr = sum(g["reserved"] for g in geo)
    require(nr == int(expected["component_contains_explicit_fold4_stations"]) + int(expected["component_seeded_only_by_unknown_metadata_stations"]), "Diagnostic reservation count mismatch")
    comp = Counter(g["exclusion_component"] for g in geo)
    require(len(comp) == int(expected["components"]) and max(comp.values()) == int(expected["largest_component_stations"]), "Diagnostic component structure mismatch")
    catalog, nodes, sources = rows(panel / "panel_catalog.csv"), rows(panel / "node_index.csv"), load(panel / "source_arrays.json")
    require(len(nodes) == index["station_constituent_nodes"], "Node count changed")
    require(set(n["constituent"] for n in nodes) == set(CORE), "Core set changed")
    cal = calendar(catalog, manifest["as_of_date"])
    bypart = defaultdict(list)
    weights = np.zeros(len(geo), dtype=np.int64)
    for ni, node in enumerate(nodes):
        i = int(node["station_index"])
        require(node["station_id"] == geo[i]["station_id"] and node["region_id"] == geo[i]["region_id"], "Node identity mismatch")
        node["index_row"] = ni
        bypart[node["partition"]].append(node)
        weights[i] += int(node["candidate_stop"]) - int(node["candidate_start"])
    mask = np.array([g["reserved"] for g in geo])
    retained_pool, reserved_pool = int(weights[~mask].sum()), int(weights[mask].sum())
    require(retained_pool == int(expected["currently_nonreserved_cells"]) and int(weights.sum()) == index["candidate_target_weeks"], "Diagnostic candidate pool mismatch")
    out.mkdir(mode=0o700)
    (out / "roles").mkdir()
    dump(out / "policy.json", POLICY)
    dump(out / "calendar.json", cal)
    table(out / "station_exclusion_groups.csv", list(geo[0]), geo)
    print("A1_PROTECTION_VERIFIED", json.dumps({"reserved_stations": nr, "nonreserved_candidate_pool": retained_pool}), flush=True)
    print("CALENDAR_LOCKED", json.dumps(cal), flush=True)
    support, stats, selected, buffers, origins, assignments = [], {}, {}, {}, {}, {}
    for part in sorted(sources, key=int):
        loaded = []
        for name, dtype in (("weekly_observed.npy", WEEKLY), ("candidate_windows.npy", CANDIDATE)):
            inf = sources[part][name]
            p = checked(inf["path"], inf["sha256"])
            require(p.resolve().parent == ledger / "reduced" / ("%03d" % int(part)), "Unexpected shard path")
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            require(a.ndim == 1 and a.dtype == dtype and len(a) == inf["rows"], "Array schema/count changed")
            loaded.append(a)
        w, c = loaded
        a = np.zeros(len(c), dtype=ASSIGNMENT)
        a["tile"] = -1
        accounted = 0
        for node in bypart[part]:
            i = int(node["station_index"])
            lo, hi, wl, wh = [int(node[k]) for k in ("candidate_start", "candidate_stop", "weekly_start", "weekly_stop")]
            require(0 <= lo <= hi <= len(c) and 0 <= wl < wh <= len(w), "Invalid offsets")
            ws, cs = w[wl:wh], c[lo:hi]
            require(np.all(ws["station"] == i) and np.all(cs["station"] == i) and np.all(np.diff(ws["week"]) > 0), "Misordered station slice")
            accounted += len(cs)
            pair = (node["region_id"], node["constituent"])
            s = stats.setdefault(pair, {"region_id": pair[0], "constituent": pair[1], "input_nodes": 0,
                "reserved_nodes": 0, "train_supported_nodes": 0, "training_cells": 0,
                "validation_cells": 0, "development_query_cells": 0, "adaptation_cells": 0})
            s["input_nodes"] += 1
            rec = {"region_id": pair[0], "constituent": pair[1], "station_index": i, "station_id": node["station_id"],
                   "node_index_row": node["index_row"], "training_observed_bins": 0, "training_first_week": "",
                   "training_last_week": "", "eligible": False, "reason": "reserved", "training_median": ""}
            support.append(rec)
            if geo[i]["reserved"]:
                a["role"][lo:hi] = 5
                s["reserved_nodes"] += 1
                continue
            train = ws[fit_mask(ws, cal)]
            rec["training_observed_bins"] = len(train)
            if len(train):
                rec["training_first_week"], rec["training_last_week"] = int(train["week"][0]), int(train["week"][-1])
            ok = len(train) >= 24 and two_year_span(ANCHOR + 7 * int(train["week"][0]), ANCHOR + 7 * int(train["week"][-1]))
            rec["eligible"], rec["reason"] = bool(ok), "eligible" if ok else "insufficient_training_bins_or_span"
            if not ok:
                continue
            require(np.isfinite(train["value"]).all(), "Nonfinite training observations")
            r = temporal_roles(cs, ws, cal)
            adapt = (r == 1) & (cs["target_week"] >= cal["adaptation_first_week"])
            a["role"][lo:hi], a["adaptation"][lo:hi] = r, adapt
            rec["training_median"] = float(np.median(train["value"]))
            buffers.setdefault(pair, []).append(train["value"].copy())
            selected.setdefault(pair, []).append((node, rec))
            oo = origins.setdefault(pair, {"training": set(), "validation": set()})
            oo["training"].update(map(int, cs["target_week"][r == 1]))
            oo["validation"].update(map(int, cs["target_week"][r == 2]))
            s["train_supported_nodes"] += 1
            for k, label in ((1, "training_cells"), (2, "validation_cells"), (3, "development_query_cells")):
                s[label] += int((r == k).sum())
            s["adaptation_cells"] += int(adapt.sum())
        require(accounted == len(c), "Candidate accounting differs")
        assignments[part] = a
        print("A1_PARTITION_READY", part, len(c), flush=True)
    tiles, model_nodes, scalers = [], [], {}
    for pair in sorted(stats):
        s = stats[pair]
        oo = origins.get(pair, {"training": set(), "validation": set()})
        s["training_origins"], s["validation_origins"] = len(oo["training"]), len(oo["validation"])
        s["training_eligible"] = s["train_supported_nodes"] >= 5 and s["training_cells"] >= 256 and s["training_origins"] >= 26
        s["validation_selection_feasible"] = s["validation_cells"] >= 20 and s["validation_origins"] >= 4
        s["s1_selection_feasible"] = bool(s["training_eligible"] and s["validation_selection_feasible"] and s["adaptation_cells"] > 0)
        group = selected.get(pair, [])
        if not s["training_eligible"]:
            for node, rec in group:
                a = assignments[node["partition"]][int(node["candidate_start"]):int(node["candidate_stop"])]
                a["role"], a["adaptation"] = 6, False
            buffers.pop(pair, None)
            continue
        vals = np.concatenate(buffers.pop(pair))
        low, high = float(vals.min()), float(vals.max())
        require(np.isfinite(high - low), "Unrepresentable training range")
        scaler_id = "|".join(pair)
        scalers[scaler_id] = {"region_id": pair[0], "constituent": pair[1], "minimum": low, "maximum": high,
            "scale": high - low if high > low else 1.0, "constant_training_range": low == high,
            "training_panel_median": float(np.median(vals)), "fitting_bins": len(vals),
            "fit_available_by": cal["training_labels_available_by"]}
        group.sort(key=lambda nr: (geo[int(nr[0]["station_index"])]["latitude"], geo[int(nr[0]["station_index"])]["longitude"], nr[0]["station_id"]))
        for start in range(0, len(group), 256):
            chunk = group[start:start + 256]
            tile = len(tiles)
            order = hashlib.sha256(("\n".join(n["station_id"] for n, _ in chunk) + "\n").encode()).hexdigest()
            tiles.append({"tile": tile, "region_id": pair[0], "constituent": pair[1], "nodes": len(chunk), "node_order_sha256": order})
            for rank, (node, rec) in enumerate(chunk):
                require(not geo[int(node["station_index"])]["reserved"], "Reserved context node selected")
                a = assignments[node["partition"]][int(node["candidate_start"]):int(node["candidate_stop"])]
                a["tile"] = tile
                model_nodes.append({**rec, "tile": tile, "node_position": rank, "node_order_sha256": order, "scaler_id": scaler_id})
    counts, per_core, role_hashes, adaptation = Counter(), defaultdict(Counter), {}, 0
    for part, a in assignments.items():
        require(np.all(~a["adaptation"] | (a["role"] == 1)), "Adaptation outside fitting")
        require(np.all(a["tile"][np.isin(a["role"], [1, 2, 3])] >= 0), "Active target has no tile")
        require(np.all(a["tile"][a["role"] == 5] == -1), "Reserved target entered tile")
        local = {ROLE[k]: int((a["role"] == k).sum()) for k in ROLE}
        counts.update(local)
        code = CORE[int(part) // manifest["config"]["station_buckets"]]
        require(all(n["constituent"] == code for n in bypart[part]), "Constituent shard mapping")
        per_core[code].update(local)
        per_core[code]["adaptation_training_cells"] += int(a["adaptation"].sum())
        adaptation += int(a["adaptation"].sum())
        path = out / "roles" / ("%03d.npy" % int(part))
        with path.open("xb") as f:
            np.save(f, a, allow_pickle=False)
        role_hashes[str(path.relative_to(out))] = sha(path)
    require(sum(counts.values()) == index["candidate_target_weeks"] and counts[ROLE[5]] == reserved_pool, "Final count reconciliation")
    table(out / "node_training_support.csv", list(support[0]), support)
    table(out / "region_training_support.csv", list(next(iter(stats.values()))), [stats[p] for p in sorted(stats)])
    table(out / "model_nodes.csv", list(model_nodes[0]) if model_nodes else list(support[0]) + ["tile", "node_position", "node_order_sha256", "scaler_id"], model_nodes)
    table(out / "tiles.csv", ["tile", "region_id", "constituent", "nodes", "node_order_sha256"], tiles)
    table(out / "candidate_role_counts.csv", ["role", "count"], [{"role": label, "count": counts[label]} for label in ROLE.values()])
    table(out / "constituent_role_counts.csv", ["constituent"] + list(ROLE.values()) + ["adaptation_training_cells"],
          [{"constituent": c, **{k: per_core[c][k] for k in list(ROLE.values()) + ["adaptation_training_cells"]}} for c in CORE])
    dump(out / "transforms.json", scalers)
    dump(out / "role_schema.json", {"roles": ROLE, "alignment": "unchanged candidate_windows.npy row order", "adaptation_is_subset_of_training": True})
    amendment = {"id": AMENDMENT, "previous_contract": str(previous), "diagnostic": str(diagnostic),
        "changes": ["Remove region-only reservation edges; all other edges/seeds retained",
                    "Use training through 2014, validation 2015-2019, developmental queries from 2020",
                    "Local adaptation uses full 2010-2014 weeks inside global training"],
        "diagnostic_graph_stage_reproduced": "plus_main_basin", "nonreserved_candidate_pool": retained_pool,
        "reserved_candidate_pool": reserved_pool, "released_region_only_candidate_cells": old["candidate_role_counts"][ROLE[5]] - reserved_pool,
        "explicit_fold4_stations_released": 0, "protected_context_nodes_allowed": False,
        "future_whole_region_transfer_claim_authorized": False,
        "all_queries_developmental": True, "source_policy_changed": False}
    dump(out / "amendment.json", amendment)
    hashes[str(Path(__file__).resolve())] = sha(__file__)
    for path, wanted in hashes.items():
        require(sha(path) == wanted, "Input changed during build: " + path)
    dump(out / "input_hashes.json", hashes)
    outputs = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    outputs.update(role_hashes)
    result = {"status": "development_panel_contract_v2_complete", "version": VERSION, "amendment": AMENDMENT,
        "panel_index": str(panel), "ledger": str(ledger), "previous_contract": str(previous),
        "calendar": cal, "input_panels": len(stats), "input_candidate_cells": sum(counts.values()),
        "reserved_stations": nr, "reservation_components": len({r["exclusion_component"] for r in geo if r["reserved"]}),
        "nonreserved_candidate_pool_before_support": retained_pool, "candidate_role_counts": dict(counts),
        "development_training_panels": len(scalers), "development_training_regions": len({r["region_id"] for r in scalers.values()}),
        "model_nodes": len(model_nodes), "tiles": len(tiles), "s1_selection_feasible_panels": sum(s["s1_selection_feasible"] for s in stats.values()),
        "adaptation_training_cells": adaptation, "training_only_node_selection": True, "training_only_transforms": True,
        "reservation_links": LINKS, "region_only_reservation_removed": True, "diagnostic_pool_exactly_reproduced": True,
        "explicit_fold4_reserved": True, "reserved_nodes_excluded_from_context": True,
        "record_level_prior_exposure_audit_complete": False, "cross_provider_duplicate_discovery_complete": False,
        "query_interpretation": "development_only_not_independent_final_test", "whole_region_holdout_claim": False,
        "geographic_order_not_flow_routing": True, "source_allowlist": index["source_allowlist"],
        "raw_archive_rescanned": False, "source_arrays_copied": False, "prior_outputs_modified": False,
        "source_permissions_approved": False, "trend_operator_applied": False, "model_ready": False,
        "models_trained": False, "training_authorized": False, "final_test_assigned": False, "test_evaluation": False,
        "next_step": "Run full-eligible-row classical training with these roles; then implement reference GPT stages without another retention-policy sweep",
        "output_hashes": outputs}
    dump(out / "summary.json", result)
    print("REPRESENTED_CONTRACT_COMPLETE", json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "previous", "diagnostic", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--acknowledge-amendment", choices=[AMENDMENT], required=True)
    a = p.parse_args()
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and os.environ.get("SLURMD_NODENAME", "")
            and not os.environ["SLURMD_NODENAME"].lower().startswith(("login", "logon")), "Run inside a Slurm compute allocation")
    build(a.root, a.panel, a.previous, a.diagnostic, a.out)


if __name__ == "__main__":
    main()
