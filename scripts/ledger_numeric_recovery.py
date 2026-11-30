#!/usr/bin/env python3
"""Materialize a hash-guarded cache-parser correction and fork read-only scan reuse.

The historical ledger.py is retained as the reproducibility source. New snapshots
change only cache validation/aggregation and numeric-policy provenance. No raw
archive read, value-policy change, tolerance relaxation, or source deletion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil

ORIGINAL_BLOB = "20195c3aa60b3c683a4a80440ac7b4da71451bca"
POLICY = "python-float-cache-roundtrip-v1"
OLD = '''        cached = pd.to_numeric(df["numeric_value"], errors="coerce").to_numpy(dtype=np.float64)
        require(np.allclose(v, cached, rtol=1e-14, atol=0, equal_nan=True), "Cached numeric value mismatch")'''
NEW = '''        # The scan writes binary64 using %.17g. Python float reverses that
        # serialization; pandas.to_numeric is not a round-trip cache decoder.
        cached = np.fromiter(
            (float(text) if text else np.nan for text in df["numeric_value"]),
            dtype=np.float64, count=len(df))
        same = (v == cached) | (np.isnan(v) & np.isnan(cached))
        if not same.all():
            first = np.flatnonzero(~same)[:5]
            details = [{"ordinal": str(df["record_ordinal"].iloc[j]),
                        "raw_obs": str(df["raw_obs"].iloc[j]),
                        "cached_text": str(df["numeric_value"].iloc[j]),
                        "recomputed": repr(float(v[j]))} for j in first]
            raise RuntimeError("Cached numeric value mismatch after round-trip decoding: "
                               + json.dumps(details))
        # Do not reparse the serialized text again in reduce_frame. Aggregate
        # the original-source recomputation that just matched the cached float.
        df["numeric_value"] = v'''
PART_OLD = '"candidate_target_weeks": len(windows), "training_eligibility_evaluated": False,'
PART_NEW = PART_OLD + '\n        "numeric_cache_policy": "' + POLICY + '",'
MERGE_OLD = '"core_constituents": m["config"]["core_constituents"], "partitions": len(scan_result["partitions"]),'
MERGE_NEW = MERGE_OLD + '\n        "numeric_cache_policy": "' + POLICY + '",'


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


def dump(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def corrected(source):
    """Accept exactly the reviewed historical blob, never approximate matches."""
    digest = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    require(digest == ORIGINAL_BLOB, "Ledger source is not the reviewed v1 blob")
    text = source.decode("utf-8")
    for old, new in ((OLD, NEW), (PART_OLD, PART_NEW), (MERGE_OLD, MERGE_NEW)):
        require(text.count(old) == 1, "Unexpected cache patch context")
        text = text.replace(old, new, 1)
    compile(text, "ledger.py", "exec")
    return text.encode("utf-8")


def write_corrected(source, destination):
    destination = Path(destination)
    require(not destination.exists(), "Refusing to replace an existing code snapshot")
    data = corrected(Path(source).read_bytes())
    destination.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def array_expression(indices):
    values = sorted(set(indices))
    require(values, "Empty task list")
    ranges = []
    start = last = values[0]
    for value in values[1:] + [None]:
        if value is not None and value == last + 1:
            last = value
        else:
            ranges.append(str(start) if start == last else "%d-%d" % (start, last))
            start = last = value
    return ",".join(ranges)


def fork(root, parent, out, code):
    root, parent, out, code = [Path(p).resolve() for p in (root, parent, out, code)]
    require(parent.parent == root / "results" and out.parent == root / "results",
            "Recovery runs must be direct PROJECT/results children")
    require(parent != out and out.is_dir() and not any(out.iterdir()), "Use a new empty recovery run")
    require(not (parent / "summary.json").exists(), "Parent is already merged; stop for review")
    source_file = parent / "code/ledger.py"
    patched = corrected(source_file.read_bytes())
    require((code / "src/hydrocast/ledger.py").read_bytes() == source_file.read_bytes(),
            "Checkout and frozen historical ledger disagree")
    original = runpy.run_path(str(source_file))
    m = original["verify"](parent)  # Verifies metadata + archive stat/ZIP directory only.
    scan = load(parent / "scan.json")
    require(scan["all_dates_scanned"] and scan["source_member_sha256"] == m["source_member_sha256"],
            "A completed, matching source scan is required")
    require(scan["counts"] == m["history_counts"], "Scan accounting differs from historical inventory")
    total = m["partitions"]
    parts = scan["partitions"]
    require([p["index"] for p in parts] == list(range(total)), "Incomplete partition catalog")
    require(sum(p["rows"] for p in parts) == sum(c["partitioned_rows"] for c in scan["core_counts"].values()),
            "Raw partition count mismatch")
    completed, incomplete = [], []
    for part in parts:
        index = part["index"]
        path = Path(part["path"])
        require(path.is_absolute() and path.resolve().parent == parent / "raw" and path.is_file()
                and not path.is_symlink(), "Raw shard path outside completed parent scan")
        status = parent / "reduced" / ("%03d" % index) / "summary.json"
        (completed if status.is_file() else incomplete).append(index)
        failure = parent / ("failure_reduce_%d.json" % index)
        if failure.is_file():
            require(load(failure)["error"] == "RuntimeError('Cached numeric value mismatch')",
                    "Different parent failure requires review: " + str(failure))
    require(incomplete, "No unfinished partitions; stop for review")
    # One failed partition per constituent plus one previously completed partition.
    pilots = ([completed[0]] if completed else [])
    seen = set()
    for index in incomplete:
        constituent = parts[index]["constituent"]
        if constituent not in seen:
            pilots.append(index)
            seen.add(constituent)
    pilots = sorted(set(pilots))
    remaining = sorted(set(range(total)) - set(pilots))
    require(remaining, "Recovery requires at least one nonpilot partition")
    (out / "code").mkdir()
    (out / "reduced").mkdir()
    (out / "raw").mkdir()  # Intentionally empty: scan.json references immutable parent shards.
    (out / "code/ledger.py").write_bytes(patched)
    for name in ("config.json", "run.sbatch"):
        shutil.copyfile(parent / "code" / name, out / "code" / name)
    copies = ["manifest.json", "scan.json", "variable_registry.csv", "station_regions.csv",
              "core_metadata_quarantine.csv.gz", "core_source_unit_flags.csv",
              "history_run.txt", "regions_run.txt", "source_revision.txt", "software_SHA256SUMS.txt"]
    # Copy/record metadata; do not duplicate or edit the large raw shards.
    require(sha(parent / "core_metadata_quarantine.csv.gz") == scan["metadata_quarantine_sha256"],
            "Parent date quarantine changed")
    snapshots = {str(parent / name): sha(parent / name) for name in copies}
    snapshots[str(source_file)] = sha(source_file)
    for name in ("scan.json", "variable_registry.csv", "station_regions.csv", "core_metadata_quarantine.csv.gz",
                 "core_source_unit_flags.csv", "history_run.txt", "regions_run.txt"):
        shutil.copyfile(parent / name, out / name)
    (out / "source_revision.txt").write_text((parent / "source_revision.txt").read_text())
    (out / "pilot_array.txt").write_text(array_expression(pilots) + "\n")
    (out / "remaining_array.txt").write_text(array_expression(remaining) + "\n")
    m["input_hashes"].update(snapshots)
    m["input_hashes"][str(out / "scan.json")] = sha(out / "scan.json")
    m["code_sha256"] = sha(out / "code/ledger.py")
    m["numeric_cache_policy"] = POLICY
    m["recovery_parent"] = str(parent)
    m["completed_scan_reused"] = True
    dump(out / "manifest.json", m)
    audit = {"status": "numeric_recovery_prepared", "parent_run": str(parent),
             "numeric_cache_policy": POLICY, "parent_complete_partitions": len(completed),
             "parent_incomplete_partitions": len(incomplete), "all_partitions_rebuilt": total,
             "pilot_indices": pilots, "remaining_indices": remaining,
             "raw_archive_rescanned": False, "raw_shards_rewritten": False,
             "parent_modified": False, "old_derived_outputs_imported": False,
             "eligibility_or_date_policy_changed": False, "tolerance_relaxed": False,
             "original_ledger_sha256": sha(source_file), "corrected_ledger_sha256": m["code_sha256"],
             "source_member_sha256": m["source_member_sha256"], "parent_snapshot_hashes": snapshots}
    dump(out / "numeric_recovery.json", audit)
    for path, expected in snapshots.items():
        require(sha(path) == expected, "Parent changed during recovery preparation")
    print("NUMERIC_RECOVERY_PREPARED", json.dumps({k: audit[k] for k in (
        "parent_complete_partitions", "parent_incomplete_partitions", "all_partitions_rebuilt", "pilot_indices")}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("patch")
    s.add_argument("source", type=Path)
    s.add_argument("destination", type=Path)
    s = sub.add_parser("fork")
    for name in ("root", "parent", "out", "code"):
        s.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    if a.action == "patch":
        print("ROUNDTRIP_LEDGER_SNAPSHOT", write_corrected(a.source, a.destination), flush=True)
    else:
        fork(a.root, a.parent, a.out, a.code)


if __name__ == "__main__":
    main()
