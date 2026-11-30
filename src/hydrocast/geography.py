"""Read-only basin hierarchy lookup and full-history regional presence summaries.

Only local reference attributes and the completed history-v1 metadata are read.
Region keys use the documented level-4 PFAF prefix AFTER a HYBAS_ID lookup;
HYBAS_ID digits are never used to construct a parent identifier.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import zipfile

VERSION = "geography-v1"
REFERENCE_FIELDS = ("HYBAS_ID", "PFAF_ID", "MAIN_BAS", "NEXT_DOWN", "NEXT_SINK", "ENDO", "COAST", "SORT")
MISSING = {"", "nan", "none", "null", "na"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(path, fields, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    os.replace(temporary, path)


def integer(text, allow_missing=False):
    text = str(text).strip()
    if allow_missing and text.lower() in MISSING:
        return None
    try:
        n = Decimal(text)
        require(n.is_finite() and n >= 0 and n == n.to_integral_value(), "Non-integer attribute: " + text)
        return int(n)
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise RuntimeError("Invalid integer attribute: " + text) from exc


def region_from_reference(hybas, pfaf):
    """Validate the level-12 row; prefix only its hierarchical PFAF code."""
    h, p = str(integer(hybas)), str(integer(pfaf))
    require(re.fullmatch(r"[1-9]12[0-9]{6}0", h) is not None,
            "Not a standard no-lakes level-12 HYBAS_ID: " + h)
    require(re.fullmatch(r"[1-9][0-9]{11}", p) is not None,
            "Not a twelve-digit PFAF_ID: " + p)
    require(h[0] == p[0], "HYBAS/PFAF continent mismatch")
    return "pfaf4:" + p[:4]


def is_reference(name):
    base = PurePosixPath(name).name.lower()
    return (base.endswith(".dbf") and "lev12" in base
            and ("basinatlas" in base or base.startswith("hybas_"))
            and "lake" not in base)


def discover(raw):
    """No downloads, extraction, recursive archive expansion or geometry loading."""
    selected, listing = [], []
    for path in sorted(raw.rglob("*")):
        if not path.is_file():
            continue
        require(not path.is_symlink() and raw in path.resolve().parents,
                "Reference path must remain inside raw directory")
        if is_reference(path.name):
            selected.append({"path": str(path), "member": None, "bytes": path.stat().st_size})
        if path.suffix.lower() != ".zip" or path.name.lower().endswith(".zarr.zip"):
            continue
        # ZIP central-directory inspection does not decompress the raw observations.
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                name = item.filename
                geographic = any(x in name.lower() for x in ("hydroatlas", "basinatlas", "hydrobas", "hybas"))
                if geographic:
                    listing.append({"archive": str(path), "member": name,
                                    "bytes": item.file_size, "crc32": item.CRC})
                if is_reference(name):
                    require(".." not in PurePosixPath(name).parts and not name.startswith("/"),
                            "Unsafe archive reference name")
                    require(sum(i.filename == name for i in z.infolist()) == 1, "Duplicate ZIP member")
                    selected.append({"path": str(path), "member": name, "bytes": item.file_size,
                                     "crc32": item.CRC})
    return selected, listing


@contextmanager
def open_reference(source):
    if source["member"] is None:
        with Path(source["path"]).open("rb") as f:
            yield f
    else:
        with zipfile.ZipFile(source["path"]) as z:
            info = z.getinfo(source["member"])
            require(info.file_size == source["bytes"] and info.CRC == source["crc32"],
                    "Reference ZIP entry changed")
            with z.open(info) as f:
                yield f


def read_dbf(stream, wanted):
    """Parse ASCII numeric attributes only; never load shapefile geometry.

    Supported: dBASE III numeric/character fields in standard HydroATLAS DBFs.
    SHA covers header, every record, and the trailing bytes. A full ZIP read
    also lets zipfile verify CRC. Unsupported DBF variants fail explicitly.
    """
    digest, consumed = hashlib.sha256(), 0

    def read(n):
        nonlocal consumed
        b = stream.read(n)
        digest.update(b)
        consumed += len(b)
        return b

    header = read(32)
    require(len(header) == 32 and header[0] in (3, 0x83), "Unsupported or truncated DBF header")
    nrecords, hlen, rlen = struct.unpack_from("<IHH", header, 4)
    require(33 <= hlen <= 65535 and rlen > 1, "Invalid DBF lengths")
    descriptors = read(hlen - 32)
    require(len(descriptors) == hlen - 32, "Truncated DBF field descriptors")
    fields, offset, end = {}, 1, False
    for i in range(0, len(descriptors), 32):
        if descriptors[i] == 13:
            end = True
            break
        part = descriptors[i:i + 32]
        require(len(part) == 32, "Invalid DBF field record")
        name = part[:11].split(b"\0")[0].decode("ascii").upper()
        length = part[16]
        require(name not in fields and length > 0, "Invalid/duplicate DBF field")
        fields[name] = (offset, length, chr(part[11]))
        offset += length
    require(end and offset == rlen, "DBF row length differs from field layout")
    require({"HYBAS_ID", "PFAF_ID"} <= fields.keys(), "Missing basin identifiers in DBF")
    for name in set(fields) & set(REFERENCE_FIELDS):
        require(fields[name][2] in ("N", "F", "C"), "Unsupported numeric field encoding: " + name)

    found, deleted = {}, 0
    chunk_records = max(1, (4 * 1024**2) // rlen)
    for start in range(0, nrecords, chunk_records):
        number = min(chunk_records, nrecords - start)
        block = read(number * rlen)
        require(len(block) == number * rlen, "Truncated DBF records")
        for i in range(number):
            record = block[i * rlen:(i + 1) * rlen]
            if record[:1] == b"*":
                deleted += 1
                continue
            require(record[:1] == b" ", "Unknown DBF deletion marker")

            def field(name):
                a, size, _ = fields[name]
                return record[a:a + size].decode("ascii").strip()

            ident = str(integer(field("HYBAS_ID")))
            if ident not in wanted:
                continue
            require(ident not in found, "Duplicate required HYBAS_ID inside one reference")
            pfaf = str(integer(field("PFAF_ID")))
            result = {"hydrobasin_level12": ident, "pfaf12": pfaf,
                      "region_id": region_from_reference(ident, pfaf)}
            for name in REFERENCE_FIELDS[2:]:
                result[name.lower()] = integer(field(name), allow_missing=True) if name in fields else None
            found[ident] = result
    tail = bytearray()
    while True:
        b = read(1024 * 1024)
        if not b:
            break
        tail.extend(b)
        require(len(tail) <= 65536, "Unexpected DBF trailing payload")
    require(not bytes(tail).strip(b"\x00\x1a\r\n "), "Unexpected DBF trailing bytes")
    return found, {"records": nrecords, "deleted_records": deleted,
                   "matched_basin_ids": len(found), "fields": list(fields),
                   "sha256": digest.hexdigest(), "bytes_read": consumed}


def assemble_lookup(sources, wanted):
    lookup, provenance = {}, []
    for index, source in enumerate(sources):
        before = Path(source["path"]).stat()
        with open_reference(source) as f:
            mapping, audit = read_dbf(f, wanted)
        after = Path(source["path"]).stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "Reference file changed while reading")
        require(audit["bytes_read"] == source["bytes"], "Incomplete DBF read")
        provenance.append({**source, **audit})
        for ident, row in mapping.items():
            if ident in lookup:
                require(lookup[ident]["attributes"] == row, "Conflicting reference attributes for " + ident)
                lookup[ident]["sources"].append(index)
            else:
                lookup[ident] = {"attributes": row, "sources": [index]}
        print("BASIN_REFERENCE_READ", index + 1, len(mapping), flush=True)
    return lookup, provenance


def run(root, history, out):
    root, history, out = root.resolve(), history.resolve(), out.resolve()
    require(history.parent == root / "results" and out.parent == root / "results", "Runs must be PROJECT/results children")
    require(history != out and not (out / "summary.json").exists(), "Use a new output run")
    hm, hs, scan = (load(history / n) for n in ("manifest.json", "summary.json", "scan.json"))
    require(hs["status"] == "full_history_metadata_complete" and hm["version"] == "history-v1", "History stage incomplete/unsupported")
    require(hs["source_member_sha256"] == scan["source_member_sha256"], "History source hash mismatch")
    require(sha(history / "stations.csv") == hm["stations_sha256"], "Station registry changed")
    snapshots = {str(history / n): sha(history / n) for n in ("manifest.json", "summary.json", "scan.json", "stations.csv")}
    for path, expected in hm["metadata_hashes"].items():
        require(sha(path) == expected, "Source metadata changed: " + path)
        snapshots[path] = expected
    raw = (root / hm["config"]["raw_directory"]).resolve()
    require(root in raw.parents, "Raw directory is outside project")
    source = hm["source"]
    require(Path(source["path"]).resolve() == raw / "auxiliary.zip", "Unexpected history source location")
    st = Path(source["path"]).stat()
    require(st.st_size == source["bytes"] and st.st_mtime_ns == source["mtime_ns"], "Source archive changed")
    with zipfile.ZipFile(source["path"]) as z:
        item = z.getinfo(source["member"])
        require(item.CRC == source["member_crc32"] and item.file_size == source["member_bytes"], "Raw member changed")

    stations = list(rows(history / "stations.csv"))
    require(len({r["station_id"] for r in stations}) == len(stations), "Duplicate stations")
    wanted = {r["hydrobasin_level12"] for r in stations if r["hydrobasin_level12"]}
    references, listing = discover(raw)
    dump(out / "reference_inventory.json", {"selected_dbf_sources": references, "geographic_archive_members": listing})
    require(references, "No supported local level-12 basin DBF found; inspect reference_inventory.json. No parent IDs were inferred.")
    lookup, provenance = assemble_lookup(references, wanted)
    dump(out / "reference_provenance.json", provenance)
    require(lookup, "No station basin IDs matched the discovered reference tables")

    mapped = []
    for i, s in enumerate(stations):
        ident = s["hydrobasin_level12"]
        entry = lookup.get(ident)
        row = {"station_index": i, "station_id": s["station_id"], "hydrobasin_level12": ident,
               "region_id": "", "pfaf12": "", "status": "missing_level12" if not ident else "unmatched_level12",
               "reference_source_indices": "", "main_bas": "", "next_down": "", "next_sink": "",
               "endo": "", "coast": "", "sort": ""}
        if entry:
            row.update(entry["attributes"])
            row["status"] = "matched_reference_hierarchy"
            row["reference_source_indices"] = ";".join(map(str, entry["sources"]))
        mapped.append(row)
    write_csv(out / "station_regions.csv", list(mapped[0]), mapped)
    write_csv(out / "unmapped_stations.csv", list(mapped[0]), (r for r in mapped if r["status"] != "matched_reference_hierarchy"))

    totals, reconciliation, coverage_hashes = {}, [], {}
    for index, code in enumerate(hm["codes"]):
        folder = history / "coverage" / ("%03d" % index)
        report = load(folder / "summary.json")
        path = folder / "station_support.csv"
        require(report["constituent"] == code and report["input_sha256"] == scan["shards"][index]["sha256"], "Coverage identity mismatch")
        require(sha(path) == report["output_hashes"][path.name], "Station support changed")
        snapshots[str(folder / "summary.json")] = sha(folder / "summary.json")
        coverage_hashes[str(path)] = report["output_hashes"][path.name]
        seen, days, weeks, assigned = set(), 0, 0, 0
        for r in rows(path):
            i = int(r["station_index"])
            require(0 <= i < len(mapped) and i not in seen, "Duplicate/invalid station support")
            seen.add(i)
            s = mapped[i]
            require(r["station_id"] == s["station_id"] and r["hydrobasin_level12"] == s["hydrobasin_level12"]
                    and r["constituent"] == code, "Station support alignment")
            d, w = int(r["distinct_raw_days"]), int(r["occupied_weeks"])
            days += d
            weeks += w
            region = s["region_id"] or "UNMAPPED"
            assigned += bool(s["region_id"])
            key = (region, code)
            item = totals.setdefault(key, {"region_id": region, "constituent": code, "stations": 0,
                "distinct_station_days": 0, "occupied_station_weeks": 0,
                "raw_days_before_1980": 0, "first_raw_date": r["first_raw_date"], "last_raw_date": r["last_raw_date"]})
            item["stations"] += 1
            item["distinct_station_days"] += d
            item["occupied_station_weeks"] += w
            item["raw_days_before_1980"] += int(r["raw_days_before_1980"])
            item["first_raw_date"] = min(item["first_raw_date"], r["first_raw_date"])
            item["last_raw_date"] = max(item["last_raw_date"], r["last_raw_date"])
        require(len(seen) == report["stations"] and days == report["distinct_station_days"]
                and weeks == report["occupied_station_weeks"], "Regional totals do not reconcile")
        reconciliation.append({"constituent": code, "stations_with_raw_presence": len(seen),
            "mapped_stations": assigned, "unmapped_stations": len(seen) - assigned,
            "occupied_station_weeks": weeks, "counts_reconciled": True})
    presence = [totals[k] for k in sorted(totals)]
    require(presence, "No region presence records")
    write_csv(out / "region_constituent_presence.csv", list(presence[0]), presence)
    write_csv(out / "reconciliation.csv", list(reconciliation[0]), reconciliation)
    dump(out / "input_hashes.json", {**snapshots, **coverage_hashes})
    for path, expected in {**snapshots, **coverage_hashes}.items():
        require(sha(path) == expected, "Input changed during regionalization: " + path)
    statuses = Counter(r["status"] for r in mapped)
    missing_ids = sorted(wanted - set(lookup))
    dump(out / "unmatched_basin_ids.json", missing_ids)
    result = {"status": "regional_presence_complete" if not missing_ids else "regional_presence_partial_unmatched_ids",
        "version": VERSION, "history_run": str(history), "stations": len(mapped),
        "station_mapping_counts": dict(statuses), "level12_ids_requested": len(wanted),
        "level12_ids_matched": len(lookup), "level4_pfaff_regions": len({r["region_id"] for r in mapped if r["region_id"]}),
        "constituents": len(reconciliation), "region_constituent_pairs": sum(k[0] != "UNMAPPED" for k in totals),
        "region_key_definition": "pfaf4:<first four digits of reference PFAF_ID after exact level-12 HYBAS_ID lookup>",
        "hydrobasin_level4_published_ids_assigned": False,
        "matched_assignments_follow_documented_hierarchy": True,
        "all_nonmissing_level12_ids_resolved": not missing_ids,
        "spatial_join_performed": False, "connected_holdouts_constructed": False,
        "weekly_counts_are_observation_presence_only": True, "raw_exact_values_reconstructed": False,
        "date_quarantine_unchanged": True, "numeric_observations_loaded": False,
        "new_training": False, "test_evaluation": False, "formal_gate_approval": False,
        "next_step": "raw-exact ledger and weekly feasibility; review unmapped stations before panel inclusion",
        "output_hashes": {p.name: sha(p) for p in out.glob("*.csv")}}
    dump(out / "summary.json", result)
    print("REGIONAL_PRESENCE_COMPLETE" if not missing_ids else "REGIONAL_PRESENCE_PARTIAL", json.dumps(result), flush=True)
    return 0 if not missing_ids else 2


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--history-run", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args(argv)
    require(a.run.is_dir(), "Output run must already exist")
    try:
        return run(a.project_root, a.history_run, a.run)
    except Exception as exc:
        dump(a.run / "failure.json", {"error": repr(exc), "new_training": False})
        raise


if __name__ == "__main__":
    sys.exit(main())
