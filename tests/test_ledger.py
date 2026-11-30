"""Synthetic correctness fixtures only; never scientific observations."""
import csv
from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
from hydrocast import ledger as L

ROOT = Path(__file__).resolve().parents[1]


def config():
    c = json.loads((ROOT / "configs/raw_exact_weekly.json").read_text())
    c["core_constituents"] = ["TEMP", "NO3N"]
    c["unit_aliases"] = [a for a in c["unit_aliases"] if a["constituent"] == "TEMP"]
    c["station_buckets"], c["chunk_rows"] = 2, 7
    return c


def row(day="1950-01-03", value="4", code="TEMP", site="wqms_001", source="WQP", unit="deg C", flag=""):
    return dict(zip(L.RAW, [site, day, code, source, value, unit, flag, ""]))


def metadata():
    return {"config": config(), "policy": {
        "TEMP": {"target_unit": "deg C", "minimum": -5, "maximum": 50},
        "NO3N": {"target_unit": "mg/L", "minimum": 0, "maximum": 100}},
        "as_of_date": "2026-11-30"}


def ledger_rows(raw):
    f = pd.DataFrame(raw, columns=L.RAW).fillna("")
    d = np.array([L.parse_day(x) for x in f["dates"]])
    s = np.array([0 if v == "wqms_001" else 1 for v in f["wqms_id"]])
    values, bits = L.classify(f, "TEMP", d, s, metadata())
    f["record_ordinal"] = np.arange(1, len(f) + 1)
    f["constituent"], f["station_index"], f["day"] = "TEMP", s, d
    f["numeric_value"], f["reason_bits"] = values, bits
    return f[L.LEDGER]


def make_fixture(root):
    raw = root / "data/raw/full/yoda_original/original"
    raw.mkdir(parents=True)
    h, g, out = (root / "results" / n for n in ("history", "regions", "weekly"))
    for path in (h, g, out): path.mkdir(parents=True)
    cfg = config()
    cfgpath = out / "config.json"
    cfgpath.write_text(json.dumps(cfg))
    rawrows = []
    for i in range(36):
        day = date(1950, 1, 3) + timedelta(days=7*i)
        rawrows.extend([row(day.isoformat(), str(4 + i % 3)), row(day.isoformat(), "1.2", "NO3N", "wqms_002", unit="mg/L")])
    # Duplicate/flagged days cross chunk boundaries on purpose.
    rawrows += [row("1950-01-03", "4"), row("1950-01-10", "2", flag="<"),
                row("1894-08-30", "3"), row("2037-08-20", "3"), row("31/02/2000", "3")]
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=L.RAW)
    w.writeheader(); w.writerows(rawrows)
    content = text.getvalue().encode()
    var = "variable_code,variable,target_unit,plausible_min,plausible_max\nTEMP,Temperature,deg C,-5,50\nNO3N,Nitrate,mg/L,0,100\n"
    archive = raw / "auxiliary.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("auxiliary/combined_wqms_dataset.csv", content)
        z.writestr("auxiliary/wq_variable_list.csv", var)
    stations = [{"station_id": "wqms_001", "hydrobasin_level12": "1120000010"},
                {"station_id": "wqms_002", "hydrobasin_level12": "1120000020"}]
    L.write_csv(h / "stations.csv", list(stations[0]), stations)
    mapped = [{"station_index": i, **r, "region_id": "pfaf4:1111", "status": "matched_reference_hierarchy"} for i, r in enumerate(stations)]
    L.write_csv(g / "station_regions.csv", list(mapped[0]), mapped)
    with zipfile.ZipFile(archive) as z: inf = z.getinfo("auxiliary/combined_wqms_dataset.csv")
    st = archive.stat()
    source = {"path": str(archive), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "member": inf.filename,
              "member_bytes": inf.file_size, "member_crc32": inf.CRC}
    counts = {"raw_rows": len(rawrows), "parseable_date_rows": len(rawrows)-1, "unparsed_date_rows": 1,
              "future_date_rows": 1, "unknown_station_rows": 0, "unknown_variable_rows": 0,
              "indexed_rows": len(rawrows)-2, "quarantined_rows_union": 2}
    digest = hashlib.sha256(content).hexdigest()
    L.dump(h / "manifest.json", {"source": source, "as_of_date": "2026-11-30", "codes": cfg["core_constituents"],
        "aliases": {"TEMP": "TEMP", "NO3N": "NO3N"}, "stations_sha256": L.sha(h / "stations.csv"), "metadata_hashes": {}})
    L.dump(h / "summary.json", {"status": "full_history_metadata_complete"})
    L.dump(h / "scan.json", {"source_member_sha256": digest, "counts": counts})
    L.dump(g / "summary.json", {"status": "regional_presence_complete", "all_nonmissing_level12_ids_resolved": True,
        "history_run": str(h), "output_hashes": {"station_regions.csv": L.sha(g / "station_regions.csv")}})
    return h, g, out, cfgpath


class ExactRules(unittest.TestCase):
    def test_ancient_day_first_and_invalid(self):
        self.assertEqual(L.iso(L.parse_day("30/08/1894")), "1894-08-30")
        self.assertLess(L.weeks([L.parse_day("1894-08-30")])[0], 0)
        self.assertEqual(L.parse_day("31/02/2000"), L.INVALID_DAY)

    def test_week_right_closed(self):
        d = L.ANCHOR
        self.assertEqual(L.weeks([d-7, d-6, d, d+1]).tolist(), [-1, 0, 0, 1])

    def test_alias_is_source_specific(self):
        f = ledger_rows([row(unit="cel", source="UK-EA"), row(unit="cel", source="WQP")])
        self.assertEqual(f.reason_bits.iloc[0], 0)
        self.assertTrue(f.reason_bits.iloc[1] & L.REASONS["unit_not_supported"])

    def test_negative_temperature_allowed(self):
        self.assertEqual(ledger_rows([row(value="-2")]).reason_bits.iloc[0], 0)

    def test_nonexact_and_nonfinite(self):
        f = ledger_rows([row(value="inf"), row(flag="<"), row(value="not-a-number"), row(value="99")])
        self.assertTrue((f.reason_bits != 0).all())

    def test_source_restriction_not_silently_expanded(self):
        self.assertTrue(ledger_rows([row(source="OTHER")]).reason_bits.iloc[0] & L.REASONS["source_not_in_core_policy"])

    def test_any_bad_record_rejects_whole_day(self):
        d, decisions, lineage, s = L.reduce_frame(ledger_rows([row(), row(flag="<")]), 7)
        self.assertEqual(len(d), 0)
        self.assertEqual(s["rejected_days"], 1)
        self.assertEqual(len(lineage), 0)

    def test_identical_source_duplicates_and_lineage(self):
        d, _, lineage, s = L.reduce_frame(ledger_rows([row(), row(), row(value="8")]), 7)
        self.assertEqual(d["value"].tolist(), [6.0])
        self.assertEqual(s["duplicate_rows_removed"], 1)
        self.assertEqual(lineage.representative_record_ordinal.tolist(), [1, 1, 3])

    def test_providers_not_deduplicated(self):
        d, _, _, s = L.reduce_frame(ledger_rows([row(), row(source="GEMSTAT")]), 7)
        self.assertEqual(s["duplicate_rows_removed"], 0)
        self.assertEqual(int(d["distinct_samples"][0]), 2)

    def test_equal_day_weight_not_raw_sample_weight(self):
        d, _, _, _ = L.reduce_frame(ledger_rows([row(value="2"), row(value="4"), row("1950-01-04", "9")]), 7)
        w, _ = L.weekly_and_windows(d, config())
        self.assertEqual(w["value"].tolist(), [6.0])
        self.assertEqual(w["observed_days"].tolist(), [2])
        self.assertEqual(w["all_days_available_at"].tolist(), [L.parse_day("1950-01-11")])

    def test_history_availability_three_measured_bins(self):
        raw = [row((date(1950, 1, 3)+timedelta(days=7*i)).isoformat(), "4") for i in range(8)]
        d, _, _, _ = L.reduce_frame(ledger_rows(raw), 7)
        w, windows = L.weekly_and_windows(d, config())
        self.assertEqual(len(windows), 4)  # Week index 4 is earliest with >=3 available bins.
        self.assertEqual(int(windows["observed_history_bins"][0]), 3)
        self.assertTrue(np.all(windows["newest_observation_age_days"] >= 7))

    def test_stale_history_rejected(self):
        raw = [row((date(1950,1,3)+timedelta(days=7*i)).isoformat()) for i in [0,1,2,10]]
        d, _, _, _ = L.reduce_frame(ledger_rows(raw), 7)
        _, windows = L.weekly_and_windows(d, config())
        self.assertEqual(len(windows), 0)

    def test_empty_partition(self):
        d, _, _, s = L.reduce_frame(pd.DataFrame(columns=L.LEDGER), 7)
        w, windows = L.weekly_and_windows(d, config())
        self.assertEqual((len(d), len(w), len(windows), s["days"]), (0,0,0,0))


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.h, self.g, self.out, self.cfg = make_fixture(self.root)
        L.initialize(self.root, self.h, self.g, self.out, self.cfg)

    def tearDown(self): self.temp.cleanup()

    def test_end_to_end_all_dates_reconcile_and_resume(self):
        L.scan(self.out)
        original = L.load(self.out / "scan.json")
        self.assertEqual(original["counts"]["quarantined_rows_union"], 2)
        L.scan(self.out)  # Verified no-op.
        for i in range(4):
            L.reduce_partition(self.out, i)
            L.reduce_partition(self.out, i)
        L.merge(self.out)
        s = L.load(self.out / "summary.json")
        self.assertEqual(s["status"], "raw_exact_weekly_core_complete")
        self.assertFalse(s["training_eligibility_evaluated"])
        table = L.csv_rows(self.out / "core_reconstruction.csv")
        self.assertEqual(table[0]["first_exact_day"], "1894-08-30")
        self.assertEqual(int(table[0]["exact_days"]), 36)
        self.assertEqual(int(table[1]["exact_days"]), 36)
        self.assertEqual(int(table[0]["duplicate_rows_removed"]), 1)
        self.assertEqual(s["observed_weekly_values"], 72)
        self.assertGreater(s["history_supported_target_cells"], 0)

    def test_history_hash_changes_fail(self):
        (self.h / "stations.csv").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Changed input"):
            L.verify(self.out)

    def test_source_mutation_fails(self):
        raw = self.root / "data/raw/full/yoda_original/original/auxiliary.zip"
        with raw.open("ab") as f: f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Raw archive changed"):
            L.verify(self.out)

    def test_reduction_requires_matching_raw_shard(self):
        L.scan(self.out)
        with (self.out / "raw/000.csv.gz").open("ab") as f: f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "shard changed"):
            L.reduce_partition(self.out, 0)

    def test_incomplete_merge_fails(self):
        L.scan(self.out)
        with self.assertRaises(FileNotFoundError): L.merge(self.out)

    def test_changed_reduction_output_blocks_merge(self):
        L.scan(self.out)
        for i in range(4): L.reduce_partition(self.out, i)
        with (self.out / "reduced/000/daily_exact.npy").open("ab") as f: f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "output changed"):
            L.merge(self.out)

    def test_unknown_unit_is_preserved_in_raw_ledger(self):
        L.scan(self.out)
        # All input rows remain available, including qualifiers and quarantined dates.
        n = 0
        for p in (self.out / "raw").glob("*.csv.gz"):
            d = pd.read_csv(p, dtype=str, keep_default_na=False)
            n += len(d)
        q = pd.read_csv(self.out / "core_metadata_quarantine.csv.gz", dtype=str)
        self.assertEqual(n + len(q), L.load(self.out / "scan.json")["counts"]["raw_rows"])


if __name__ == "__main__": unittest.main()
