"""Synthetic panel-index tests. No Slurm, network, or real observations used."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "src/hydrocast/panel_index.py"
spec = importlib.util.spec_from_file_location("panel_index", SOURCE)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def daily(station, days, values=None, delays=None):
    a = np.zeros(len(days), p.DTYPES["daily_exact.npy"])
    a["station"], a["day"] = station, days
    a["value"] = np.arange(len(days), dtype=float) if values is None else values
    a["available_day"] = a["day"] + (7 if delays is None else np.array(delays))
    a["raw_rows"] = a["distinct_samples"] = 1
    return a


def weekly(d):
    # Fixture deliberately has one daily value per station/week.
    w = np.zeros(len(d), p.DTYPES["weekly_observed.npy"])
    w["station"], w["week"] = d["station"], (d["day"] - p.ANCHOR + 6) // 7
    w["value"], w["observed_days"] = d["value"], 1
    w["last_observed_day"], w["all_days_available_at"] = d["day"], d["available_day"]
    return w


def candidates(d, w):
    # Independent oracle for fixed seven-day delay and full historical bins.
    result = []
    for row in w:
        sid, wk = int(row["station"]), int(row["week"])
        origin = p.ANCHOR + 7 * (wk - 1)
        ds = d[(d["station"] == sid) & (d["day"] > origin - 84)
               & (d["available_day"] <= origin)]
        hist = np.unique((ds["day"] - p.ANCHOR + 6) // 7)
        age = int(origin - ds["day"].max()) if len(ds) else 999
        if len(hist) >= 3 and age <= 28:
            result.append((sid, wk, origin, len(hist), age))
    return np.array(result, dtype=p.DTYPES["candidate_windows.npy"])


class Histories(unittest.TestCase):
    def test_available_only_not_recent_or_future(self):
        o = p.ANCHOR
        d = daily(0, [o-84, o-21, o-14, o-7, o-1, o+1], [999, 2, 4, 6, 9999, 99999])
        x, observed, age, ok = p.asof_history(d, o)
        self.assertTrue(ok)
        self.assertEqual(observed.sum(), 3)
        self.assertEqual(age, 7)
        self.assertTrue(np.isnan(x[-1]))
        self.assertTrue(np.array_equal(x[observed], [2,4,6]))

    def test_target_change_does_not_affect_inputs(self):
        o = p.ANCHOR
        d = daily(0, [o-21, o-14, o-7, o+1])
        x = p.asof_history(d, o)[0]
        d["value"][-1] = -1e100
        np.testing.assert_equal(x, p.asof_history(d, o)[0])

    def test_partial_availability_daily_mean(self):
        o = p.ANCHOR
        d = daily(0, [o-15, o-14], [2, 100], [7, 30])
        x, obs, age, ok = p.asof_history(d, o)
        self.assertEqual(x[obs][0], 2)
        self.assertEqual(age,15)
        self.assertFalse(ok)

    def test_empty_missing_stays_missing(self):
        x, obs, age, ok = p.asof_history(daily(0, []), p.ANCHOR)
        self.assertTrue(np.isnan(x).all())
        self.assertFalse(obs.any() or ok)
        self.assertIsNone(age)

    def test_old_only_ineligible(self):
        d = daily(0, [p.ANCHOR-70,p.ANCHOR-63,p.ANCHOR-56])
        self.assertFalse(p.asof_history(d,p.ANCHOR)[3])

    def test_negative_week_and_year(self):
        o = p.ANCHOR-7*100
        x, obs, age, ok = p.asof_history(daily(0,[o-21,o-14,o-7]),o)
        self.assertTrue(ok)
        self.assertEqual(obs.sum(),3)
        self.assertEqual(p.years(np.array([-1]))[0],1969)

    def test_invalid_origin(self):
        with self.assertRaises(RuntimeError):
            p.asof_history(daily(0,[]),p.ANCHOR+1)

    def test_duplicate_days_rejected(self):
        with self.assertRaises(RuntimeError):
            p.asof_history(daily(0,[1,1]),p.ANCHOR)

    def test_mixed_stations_rejected(self):
        d = daily(0,[1,2]); d["station"][1] = 1
        with self.assertRaises(RuntimeError):
            p.asof_history(d,p.ANCHOR)


class Index(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ledger = self.root / "ledger"
        self.ledger.mkdir()
        self.out = self.root / "panel_index"
        stations = [{"station_index":i,"station_id":"station_%02d"%i,"region_id":"pfaf4:%d"%(1157+i),
                     "status":"matched_reference_hierarchy"} for i in range(2)]
        p.write_csv(self.ledger/"station_regions.csv", list(stations[0]), stations)
        parts, support = [], []
        total = dict(exact_days=0,observed_weeks=0,candidate_target_weeks=0)
        for idx, code in enumerate(p.CORE):
            folder = self.ledger/"reduced"/("%03d"%idx)
            folder.mkdir(parents=True)
            d = np.concatenate([daily(i,p.ANCHOR+7*np.arange(-18,20,1+i),
                                       values=np.full(len(np.arange(-18,20,1+i)),0.0007)) for i in range(2)])
            w = weekly(d); c = candidates(d,w)
            hashes = {}
            for name,a in zip(p.DTYPES,(d,w,c)):
                np.save(folder/name,a,allow_pickle=False)
                hashes[name] = p.sha(folder/name)
            counts = dict(exact_days=len(d),observed_weeks=len(w),candidate_target_weeks=len(c))
            ps = {"index":idx,"constituent":code,"input_sha256":"synthetic-raw",
                  "numeric_cache_policy":"python-float-cache-roundtrip-v1",**counts,"output_hashes":hashes}
            p.dump(folder/"summary.json",ps)
            for key,value in counts.items(): total[key]+=value
            parts.append({"index":idx,"constituent":code,"bucket":0,"sha256":"synthetic-raw"})
            for sid in range(2):
                support.append({"region_id":stations[sid]["region_id"],"constituent":code,"stations":1,
                    "exact_days":int((d["station"]==sid).sum()),"observed_weeks":int((w["station"]==sid).sum()),
                    "candidate_target_weeks":int((c["station"]==sid).sum())})
        p.write_csv(self.ledger/"region_weekly_support.csv",list(support[0]),support)
        (self.ledger/"core_reconstruction.csv").write_text("synthetic fixture\n")
        p.dump(self.ledger/"scan.json",{"partitions":parts})
        p.dump(self.ledger/"manifest.json",{"config":{"history_bins":12,"reporting_delay_days":7,
            "week_anchor":"1980-01-07","week_closed":"right","min_observed_history_bins":3,
            "max_observation_age_days":28,"station_buckets":1},
            "stations_sha256":p.sha(self.ledger/"station_regions.csv")})
        self.summary = {"status":"raw_exact_weekly_core_complete", "numeric_cache_policy":"python-float-cache-roundtrip-v1",
            "core_constituents":p.CORE,"training_validation_test_assigned":False,"partitions":10,
            "exact_daily_values":total["exact_days"],"observed_weekly_values":total["observed_weeks"],
            "history_supported_target_cells":total["candidate_target_weeks"],"region_constituent_pairs_with_exact_values":20,
            "source_allowlist":["synthetic-only"],"output_hashes":{n:p.sha(self.ledger/n) for n in
            ("core_reconstruction.csv","region_weekly_support.csv")}}
        p.dump(self.ledger/"summary.json",self.summary)
        self.before = {path:p.sha(path) for path in self.ledger.rglob("*") if path.is_file()}

    def tearDown(self): self.tmp.cleanup()

    def test_full_build_and_reader_no_changes(self):
        p.build(self.ledger,self.out)
        s = p.load(self.out/"summary.json")
        self.assertEqual(s["region_constituent_panels"],20)
        self.assertEqual(s["exact_days"],self.summary["exact_daily_values"])
        self.assertFalse(s["normalization_fitted"] or s["training_validation_test_assigned"])
        self.assertTrue(any(int(r["year"])<1980 for r in p.rows(self.out/"constituent_year_support.csv")))
        reader = p.PanelReader(self.out)
        b = reader.history("pfaf4:1157","TEMP",p.ANCHOR,station_indices=[0])
        self.assertEqual(b["raw_history"].shape,(1,12))
        self.assertTrue(b["origin_eligible"][0]); self.assertFalse(b["model_ready"])
        for path, expected in self.before.items(): self.assertEqual(p.sha(path),expected)
        self.assertFalse(list(self.out.rglob("*.npy")))

    def test_changed_array_rejected(self):
        with (self.ledger/"reduced/000/daily_exact.npy").open("ab") as f: f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError,"Derived array changed"):
            p.build(self.ledger,self.out)
        self.assertFalse((self.out/"summary.json").exists())

    def test_wrong_numeric_policy_rejected(self):
        self.summary["numeric_cache_policy"]="old"
        p.dump(self.ledger/"summary.json",self.summary)
        with self.assertRaisesRegex(RuntimeError,"Uncorrected"):
            p.build(self.ledger,self.out)
        self.assertFalse(self.out.exists())

    def test_duplicate_build_no_overwrite(self):
        p.build(self.ledger,self.out)
        digest = p.sha(self.out/"summary.json")
        with self.assertRaises(RuntimeError): p.build(self.ledger,self.out)
        self.assertEqual(p.sha(self.out/"summary.json"),digest)

    def test_global_counts_fail_closed(self):
        self.summary["exact_daily_values"] += 1
        p.dump(self.ledger/"summary.json",self.summary)
        with self.assertRaisesRegex(RuntimeError,"Global reconciliation"):
            p.build(self.ledger,self.out)
        self.assertFalse((self.out/"summary.json").exists())

    def test_reader_rejects_modified_source(self):
        p.build(self.ledger,self.out)
        reader = p.PanelReader(self.out)
        with (self.ledger/"reduced/000/daily_exact.npy").open("ab") as f:f.write(b"x")
        with self.assertRaises(RuntimeError): reader.history("pfaf4:1157","TEMP",p.ANCHOR)

    def test_cli_rejects_login_execution(self):
        env = dict(os.environ,SLURM_JOB_ID="1",SLURMD_NODENAME="login-1")
        result = subprocess.run([sys.executable,str(SOURCE),"--ledger",str(self.ledger),"--out",str(self.out)],
                                capture_output=True,text=True,env=env)
        self.assertNotEqual(result.returncode,0)
        self.assertFalse(self.out.exists())

    def test_invalid_requested_station(self):
        p.build(self.ledger,self.out)
        with self.assertRaises(RuntimeError):
            p.PanelReader(self.out).history("pfaf4:1157","TEMP",p.ANCHOR,[100])


if __name__ == "__main__": unittest.main(verbosity=2)
