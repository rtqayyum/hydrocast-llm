"""Synthetic split/transform tests. No HPC, Slurm, real data or network is used."""
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "src/hydrocast/development_contract.py"
spec = importlib.util.spec_from_file_location("contract", MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def csv_save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def fixture(root, future_multiplier=1.0, short_nodes=False):
    ledger = root / "results/reference_ledger_compute_1"
    panel = root / "results/reference_panel_index_2"
    folder = ledger / "reduced/000"
    folder.mkdir(parents=True)
    panel.mkdir(parents=True)
    meta = root / "data/raw/full/yoda_original/original/wqms_site_info.csv"
    legacy = root / "results/g1_split_feasibility_3124931/provisional_spatial_folds.npz"
    legacy.parent.mkdir()
    stations, metadata = [], []
    for i in range(12):
        region = "pfaf4:1001" if i < 6 else "pfaf4:1002"
        stations.append({"station_index": i, "station_id": "station_%02d" % i,
            "region_id": region, "status": "matched_reference_hierarchy",
            "hydrobasin_level12": str(1120000000+i*10), "main_bas": str(100 if i < 6 else 200)})
        metadata.append({"wqms_id": stations[-1]["station_id"], "hydrobasin_level12": stations[-1]["hydrobasin_level12"],
            "wqms_lat": 10+i, "wqms_lon": 50+i, "LINKNO": 1000+i, "merged_LINKNO": 1000+i})
    csv_save(ledger / "station_regions.csv", stations)
    csv_save(meta, metadata)
    fold = np.array([0]*11+[4], dtype=np.int32)
    strict = np.arange(12, dtype=np.int32)
    np.savez(legacy, station_ids=np.array([s["station_id"] for s in stations]), strict_fold=fold, strict_component=strict)
    m.dump(ledger / "manifest.json", {"as_of_date": "2026-11-30", "stations_sha256": m.sha(ledger / "station_regions.csv"), "input_hashes": {str(meta): m.sha(meta)}})
    w, c, nodes = [], [], []
    # 2000 common weeks: training 0..1599, validation 1600..1799, query 1800..1999.
    # Last training label crosses the fitting boundary and must be purged.
    for i in range(12):
        start_w, start_c = len(w), len(c)
        for wk in range(20 if short_nodes and 2 <= i < 6 else 2000):
            v = float(i + wk / 100)
            if wk >= 1600:
                v *= future_multiplier
            end = m.ANCHOR + 7 * wk
            w.append((i, wk, v, 1, end, end+7))
            if wk >= 13:
                c.append((i, wk, end-7, 3, 14))
        nodes.append({"region_id": stations[i]["region_id"], "constituent": "TEMP", "station_index": i,
            "station_id": stations[i]["station_id"], "partition": "0", "weekly_start": start_w,
            "weekly_stop": len(w), "candidate_start": start_c, "candidate_stop": len(c)})
    np.save(folder / "weekly_observed.npy", np.array(w, dtype=m.WEEKLY), allow_pickle=False)
    np.save(folder / "candidate_windows.npy", np.array(c, dtype=m.CANDIDATE), allow_pickle=False)
    arrays = {"0": {}}
    for name in ("weekly_observed.npy", "candidate_windows.npy"):
        p = folder / name
        a = np.load(p, allow_pickle=False)
        arrays["0"][name] = {"path": str(p), "sha256": m.sha(p), "rows": len(a)}
    csv_save(panel / "node_index.csv", nodes)
    catalog = [{"region_id": r, "constituent": "TEMP", "first_exact_day": m.iso(m.ANCHOR), "last_exact_day": m.iso(m.ANCHOR+7*1999)} for r in ("pfaf4:1001", "pfaf4:1002")]
    csv_save(panel / "panel_catalog.csv", catalog)
    m.dump(panel / "source_arrays.json", arrays)
    m.dump(panel / "input_hashes.json", {str(ledger / "manifest.json"): m.sha(ledger / "manifest.json")})
    m.dump(panel / "summary.json", {"status": "regional_panel_index_complete", "version": "regional-panel-index-v1",
        "all_source_counts_reconciled": True, "ledger": str(ledger), "station_constituent_nodes": 12,
        "candidate_target_weeks": len(c), "output_hashes": {p.name: m.sha(p) for p in panel.iterdir() if p.is_file()}})
    return panel, ledger, meta, legacy


class UnitTests(unittest.TestCase):
    def test_common_calendar_pre1980_and_floors(self):
        cat = [{"first_exact_day": "1894-08-30", "last_exact_day": "2025-08-06"}]
        cal = m.calendar(cat, "2026-11-30")
        self.assertLess(cal["first_week"], 0)
        self.assertEqual(cal["train_last_week"]-cal["first_week"]+1, 8*cal["bins"]//10)
        self.assertEqual(cal["validation_last_week"]-cal["train_last_week"], cal["bins"]//10)
        self.assertLessEqual(cal["calendar_first_day"], "1894-08-30")
        self.assertGreaterEqual(cal["calendar_last_day"], "2025-08-06")
    def test_calendar_open_final_bin_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "not yet complete"):
            m.calendar([{"first_exact_day":"1900-01-01", "last_exact_day":"2025-08-06"}], "2025-08-06")
    def test_two_calendar_years(self):
        self.assertFalse(m.two_year_span(m.day("2020-02-29"), m.day("2022-02-27")))
        self.assertTrue(m.two_year_span(m.day("2020-02-29"), m.day("2022-02-28")))
    def test_carry_forward_does_not_reset_clock(self):
        x = np.array([np.nan, 2, np.nan, np.nan, np.nan, np.nan, 4, np.nan, np.nan, np.nan, np.nan, np.nan])
        np.testing.assert_array_equal(m.complete_raw(x, 9), [9,2,2,2,9,9,4,4,4,9,9,9])
        self.assertTrue(np.isnan(x[0]))
    def test_infinite_history_rejected(self):
        with self.assertRaises(RuntimeError):
            m.complete_raw(np.full(12,np.inf), 3)
    def test_identifier_does_not_merge_missing(self):
        for x in ("", "nan", "0", "-1.0"):
            self.assertIsNone(m.integer_id(x))
        self.assertEqual(m.integer_id("123.0"), "123")
        with self.assertRaises(RuntimeError):
            m.integer_id("12.3")
    def test_release_boundary_purges(self):
        w = np.zeros(4,dtype=m.WEEKLY)
        c = np.zeros(4,dtype=m.CANDIDATE)
        w["week"] = c["target_week"] = [8,9,10,11]
        w["all_days_available_at"] = [100,101,110,120]
        cal={"first_week":0,"last_week":11,"train_last_week":9,"validation_last_week":10,
             "training_labels_available_by":100,"validation_labels_available_by":110}
        np.testing.assert_array_equal(m.temporal_roles(c,w,cal), [1,4,2,3])
    def test_missing_candidate_target_fails(self):
        w=np.zeros(1,dtype=m.WEEKLY); c=np.zeros(1,dtype=m.CANDIDATE)
        c['target_week']=1
        with self.assertRaisesRegex(RuntimeError,"target missing"):
            m.temporal_roles(c,w,{})


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.panel, self.ledger, self.meta, self.legacy = fixture(self.root)
        self.out = self.root / "results/contract"
        self.before={str(p): m.sha(p) for p in self.root.rglob('*') if p.is_file()}
    def tearDown(self):
        self.tmp.cleanup()
    def run_contract(self):
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            m.build(self.root,self.panel,self.out)
        return m.load(self.out / 'summary.json')
    def test_complete_reconcile_protection_and_parent_preservation(self):
        s=self.run_contract()
        self.assertEqual(s['reserved_stations'],6)
        self.assertEqual(s['development_training_panels'],1)
        self.assertEqual(s['model_nodes'],6)
        self.assertEqual(sum(s['candidate_role_counts'].values()),12*1987)
        a=np.load(self.out/'roles/000.npy',allow_pickle=False)
        self.assertTrue((a['role'][6*1987:]==5).all())
        self.assertTrue((a['role'][a['adaptation']]==1).all())
        for p,h in self.before.items(): self.assertEqual(m.sha(p),h)
    def test_fit_values_only_from_training(self):
        self.run_contract()
        scaler=m.load(self.out/'transforms.json')['pfaf4:1001|TEMP']
        self.assertEqual(scaler['minimum'],0)
        self.assertEqual(scaler['maximum'],5+1598/100)
        self.assertEqual(scaler['fitting_bins'],6*1599)
    def test_future_values_do_not_change_selected_nodes_or_transforms(self):
        self.run_contract()
        expected = {n:(self.out/n).read_bytes() for n in ['model_nodes.csv','transforms.json','tiles.csv']}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            panel,*_=fixture(root, future_multiplier=1e8)
            import contextlib, io
            out=root/'results/contract'
            with contextlib.redirect_stdout(io.StringIO()): m.build(root,panel,out)
            for n,b in expected.items(): self.assertEqual((out/n).read_bytes(),b)
    def test_no_overwrite(self):
        self.run_contract(); old=(self.out/'summary.json').read_bytes()
        with self.assertRaises(RuntimeError): self.run_contract()
        self.assertEqual((self.out/'summary.json').read_bytes(),old)
    def test_changed_index_rejected_before_output(self):
        with (self.panel/'node_index.csv').open('a') as f: f.write('\n')
        with self.assertRaises(RuntimeError): self.run_contract()
        self.assertFalse(self.out.exists())
    def test_changed_source_array_rejected(self):
        p=self.ledger/'reduced/000/weekly_observed.npy'
        a=np.load(p,allow_pickle=False); a['value'][0]=999; np.save(p,a)
        with self.assertRaisesRegex(RuntimeError,'Changed shard'): self.run_contract()
        self.assertFalse((self.out/'summary.json').exists())
    def test_missing_legacy_map_is_not_ignored(self):
        self.legacy.unlink()
        with self.assertRaisesRegex(RuntimeError,'Required prior'): self.run_contract()
        self.assertFalse(self.out.exists())
    def test_closure_propagates_across_region_main_basin(self):
        stations=m.rows(self.ledger/'station_regions.csv'); meta=m.rows(self.meta)
        stations[0]['main_bas']='200'
        with np.load(self.legacy,allow_pickle=False) as f:
            g=m.reserve_groups(stations,meta,f['station_ids'].tolist(),f['strict_fold'],f['strict_component'])
        self.assertTrue(all(x['reserved'] for x in g))
    def test_unknown_group_reserved_not_all_missing_keys_joined(self):
        stations=m.rows(self.ledger/'station_regions.csv'); meta=m.rows(self.meta)
        with np.load(self.legacy,allow_pickle=False) as f:
            fold=f['strict_fold'].copy(); fold[0]=-1
            g=m.reserve_groups(stations,meta,f['station_ids'].tolist(),fold,f['strict_component'])
        self.assertTrue(all(x['reserved'] for x in g))
    def test_cli_login_refused(self):
        env=dict(os.environ,SLURM_JOB_ID='123',SLURMD_NODENAME='login-1')
        p=subprocess.run([sys.executable,str(MODULE),'--root',str(self.root),'--panel',str(self.panel),'--out',str(self.out)],env=env,capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0); self.assertFalse(self.out.exists())
    def test_insufficient_training_nodes_not_saved_as_model_panel(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            panel,*_=fixture(root,short_nodes=True)
            import contextlib, io
            out=root/'results/contract'
            with contextlib.redirect_stdout(io.StringIO()): m.build(root,panel,out)
            report=m.load(out/'summary.json')
            self.assertEqual(report['model_nodes'],0)
            self.assertEqual(report['development_training_panels'],0)
            self.assertGreater(report['candidate_role_counts']['panel_training_support_insufficient'],0)
            self.assertGreater(report['candidate_role_counts']['station_training_support_insufficient'],0)
            self.assertEqual(m.load(out/'transforms.json'),{})



if __name__=='__main__': unittest.main(verbosity=2)
