"""Synthetic software tests, never scientific observations."""
import csv
from datetime import date
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "src/hydrocast/history.py"
spec = importlib.util.spec_from_file_location("history", MODULE)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def text_csv(fields, rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "results/history_test"
        self.out.mkdir(parents=True)
        self.raw = self.root / "data/raw/full/yoda_original/original"
        self.raw.mkdir(parents=True)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"raw_directory": "data/raw/full/yoda_original/original",
            "start_date": None, "end_date": None, "chunk_rows": 2, "expected_constituents": 2}))
        (self.raw / "Caravan-Qual_zarr_variables.csv").write_text(text_csv(
            ["variable", "category"], [{"variable": c, "category": "water_quality"} for c in ["DO", "TEMP"]]))
        (self.raw / "wqms_site_info.csv").write_text(text_csv(
            ["wqms_id", "hydrobasin_level12"], [
                {"wqms_id": "a", "hydrobasin_level12": "1123456789.0"},
                {"wqms_id": "b", "hydrobasin_level12": "2123456789"}]))
        self.rows = [
            self.row("a", "01/01/1894", "DO"),
            self.row("a", "01/01/1894", "DO", flag="<"),
            self.row("a", "26/04/1979", "Dissolved oxygen"),
            self.row("b", "2025-09-30", "TEMP"),
            self.row("a", "31/02/2020", "DO"),
            self.row("a", "", "DO"),
            self.row("a", "01/01/9999", "DO"),
            self.row("missing", "01/01/1960", "DO"),
            self.row("a", "01/01/1970", "unregistered"),
        ]
        self.make_archive()

    def row(self, site, day, name, flag=""):
        return dict(wqms_id=site, dates=day, variable=name, source="synthetic_only",
                    limit_flag=flag, raw_unit="mg/l", raw_obs="DO_NOT_READ")

    def make_archive(self):
        with zipfile.ZipFile(self.raw / "auxiliary.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("aux/combined_wqms_dataset.csv", text_csv(
                h.COLUMNS + ["raw_obs"], self.rows))
            z.writestr("aux/wq_variable_list.csv", text_csv(["variable_code", "variable"], [
                {"variable_code": "DO", "variable": "Dissolved oxygen"},
                {"variable_code": "TEMP", "variable": "Water temperature"}]))

    def initialize(self):
        h.initialize(self.root, self.out, self.config)

    def run_all(self):
        self.initialize()
        h.scan(self.out)
        for i in range(2):
            h.coverage(self.out, i)
        h.merge(self.out)

    def test_full_pipeline(self):
        self.run_all()
        scanned = h.load(self.out / "scan.json")
        summary = h.load(self.out / "summary.json")
        self.assertEqual(scanned["counts"]["raw_rows"], 9)
        self.assertEqual(scanned["counts"]["indexed_rows"], 4)
        self.assertEqual(scanned["counts"]["quarantined_rows_union"], 5)
        self.assertEqual(scanned["counts"]["unparsed_date_rows"], 2)
        self.assertEqual(scanned["counts"]["future_date_rows"], 1)
        self.assertEqual(scanned["first_parseable_raw_date"], "1894-01-01")
        self.assertEqual(scanned["last_parseable_raw_date"], "9999-01-01")
        self.assertFalse(summary["raw_exact_values_reconstructed"])
        self.assertFalse(summary["region_map_verified"])
        self.assertFalse(summary["numeric_observations_loaded"])
        self.assertFalse(summary["test_evaluation"])
        do = h.load(self.out / "coverage/000/summary.json")
        self.assertEqual(do["indexed_raw_rows"], 3)
        self.assertEqual(do["distinct_station_days"], 2)
        self.assertEqual(do["indexed_rows_before_1980"], 3)
        self.assertEqual(do["first_indexed_date"], "1894-01-01")
        self.assertEqual(do["last_indexed_date"], "1979-04-26")
        with (self.out / "raw_year_counts.csv").open() as f:
            years = {int(r["year"]): int(r["parseable_raw_rows"]) for r in csv.DictReader(f)}
        self.assertEqual(years[1894], 2)
        self.assertEqual(sum(years.values()), 7)
        with (self.out / "basin_level4_presence.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)), [])
        # Completed outputs are re-used only after their fingerprints match.
        h.scan(self.out)
        h.coverage(self.out, 0)
        h.merge(self.out)

    def test_dates_and_ambiguous_day_first(self):
        for text, expected in [("08/03/1973", "1973-03-08"), ("1/1/1894", "1894-01-01"),
                               ("0001-01-01", "0001-01-01"), ("29/02/2000", "2000-02-29")]:
            self.assertEqual(h.iso(h.parse_day(text)), expected)
        for text in ["31/02/2020", "29/02/1900", "1992", "2020-02-30", "01/13/2020", "2025-01-01T00:00"]:
            self.assertIsNone(h.parse_day(text))

    def test_right_closed_bins_before_anchor(self):
        days = [h.parse_day(t) for t in ["1979-12-31", "1980-01-01", "1980-01-07", "1980-01-08", "1980-01-14"]]
        np.testing.assert_array_equal(h.week_index(days), [-1, 0, 0, 1, 1])
        self.assertLess(h.week_index([h.parse_day("1894-01-01")])[0], 0)

    def test_changed_raw_source_rejected(self):
        self.initialize()
        self.rows.append(self.row("a", "01/01/1895", "DO"))
        self.make_archive()
        with self.assertRaisesRegex(RuntimeError, "Source archive changed"):
            h.scan(self.out)

    def test_changed_index_shard_rejected(self):
        self.initialize()
        h.scan(self.out)
        with (self.out / "observations/000.bin").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(RuntimeError, "Changed metadata shard"):
            h.coverage(self.out, 0)

    def test_changed_summary_outputs_rejected(self):
        self.run_all()
        (self.out / "coverage/000/year_counts.csv").write_text("tampered")
        with self.assertRaisesRegex(RuntimeError, "Coverage artifact changed"):
            h.merge(self.out)

    def test_empty_constituent_is_not_missing_shard(self):
        self.rows = [self.row("a", "01/01/1894", "DO")]
        self.make_archive()
        self.run_all()
        d = h.load(self.out / "coverage/001/summary.json")
        self.assertEqual(d["indexed_raw_rows"], 0)
        self.assertIsNone(d["first_indexed_date"])

    def test_unknown_station_and_variable_not_silent(self):
        self.initialize()
        h.scan(self.out)
        d = h.load(self.out / "scan.json")
        self.assertEqual(d["unknown_station_examples_capped"], {"missing": 1})
        self.assertEqual(d["unknown_variable_examples_capped"], {"unregistered": 1})

    def test_cutoff_refused(self):
        c = h.load(self.config)
        c["start_date"] = "1980-01-01"
        self.config.write_text(json.dumps(c))
        with self.assertRaisesRegex(RuntimeError, "must not truncate history"):
            self.initialize()

    def test_duplicate_station_id_refused(self):
        p = self.raw / "wqms_site_info.csv"
        p.write_text(p.read_text() + "a,12\n")
        with self.assertRaisesRegex(RuntimeError, "Duplicate station IDs"):
            self.initialize()

    def test_duplicate_member_refused(self):
        with zipfile.ZipFile(self.raw / "auxiliary.zip", "a") as z:
            z.writestr("other/combined_wqms_dataset.csv", "foo")
        with self.assertRaisesRegex(RuntimeError, "Expected one archive member"):
            self.initialize()

    def test_missing_metadata_column_refused(self):
        (self.raw / "wqms_site_info.csv").write_text("wrong\na\n")
        with self.assertRaisesRegex(RuntimeError, "Missing station identities"):
            self.initialize()

    def test_incomplete_census_cannot_merge(self):
        self.initialize()
        h.scan(self.out)
        h.coverage(self.out, 0)
        with self.assertRaises(FileNotFoundError):
            h.merge(self.out)

    def test_no_raw_numeric_values_in_outputs(self):
        self.run_all()
        for p in self.out.rglob("*"):
            if p.suffix in (".json", ".csv", ".md"):
                self.assertNotIn("DO_NOT_READ", p.read_text())

    def test_hash_reader_complete(self):
        data = b"abc" * 100
        reader = h.HashReader(io.BytesIO(data))
        wrapped = io.BufferedReader(reader)
        self.assertEqual(wrapped.read(), data)
        import hashlib
        self.assertEqual(reader.digest.hexdigest(), hashlib.sha256(data).hexdigest())
        self.assertEqual(reader.bytes_read, len(data))


if __name__ == "__main__":
    unittest.main()
