import contextlib
import copy
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src/hydrocast'))
import train_baselines as b
import represented_contract as rc


def station_arrays(station, target_weeks):
    days = np.arange(rc.day('2010-01-01'), rc.day('2021-01-01'))
    daily = np.zeros(len(days), dtype=b.DAILY)
    daily['station'] = station; daily['day'] = days; daily['available_day'] = days + 7
    daily['value'] = 10 + station + np.sin(days/30); daily['raw_rows'] = 1; daily['distinct_samples'] = 1
    weekids = (days - rc.ANCHOR + 6)//7
    weeks = np.unique(weekids)
    weekly = np.zeros(len(weeks), dtype=rc.WEEKLY)
    for i, w in enumerate(weeks):
        k = weekids == w
        weekly[i] = station, w, daily['value'][k].mean(), int(k.sum()), int(days[k].max()), int(days[k].max()) + 7
    c = np.zeros(len(target_weeks), dtype=rc.CANDIDATE)
    for i, w in enumerate(target_weeks):
        origin = rc.ANCHOR + 7*(w-1)
        k = (days > origin-84) & (days <= origin) & (daily['available_day'] <= origin)
        bins = (days[k]-(origin-84)-1)//7
        c[i] = station, w, origin, len(np.unique(bins)), origin-int(days[k].max())
    return daily, weekly, c


def fixture(root):
    panel, contract, ledger = [root / name for name in ('panel', 'contract', 'ledger')]
    for p in (panel, contract, ledger): p.mkdir()
    (contract/'roles').mkdir()
    catalog, selected, sources, transforms, roles_counts, hashes = [], [], {}, {}, [], {}
    periods = [np.arange((rc.day('2011-01-03')-rc.ANCHOR)//7, (rc.day('2014-01-06')-rc.ANCHOR)//7, 2),
               np.arange((rc.day('2015-02-02')-rc.ANCHOR)//7, (rc.day('2015-05-04')-rc.ANCHOR)//7),
               [(rc.day('2020-05-04')-rc.ANCHOR)//7]]
    ww = np.concatenate(periods).astype(int)
    for part, code in enumerate(rc.CORE):
        directory = ledger/('%03d'%part); directory.mkdir()
        dd, ws, cs, assigns = [], [], [], []
        td = tw = tc = 0
        scaler = 'pfaf4:1111|' + code
        transforms[scaler] = {'minimum': 0.0, 'scale': 20.0, 'training_panel_median':10.0}
        for station in (0, 1, 2):
            d, w, c = station_arrays(station, ww)
            n = len(c)
            node = {'partition':str(part), 'station_index':str(station), 'station_id':'s%d'%station,
                    'constituent':code, 'region_id':'pfaf4:1111', 'daily_start':td, 'daily_stop':td+len(d),
                    'weekly_start':tw, 'weekly_stop':tw+len(w), 'candidate_start':tc, 'candidate_stop':tc+n}
            if station != 2:
                selected.append({'node_index_row':len(catalog), 'station_index':str(station), 'station_id':'s%d'%station,
                    'constituent':code, 'scaler_id':scaler, 'training_median':10.0+station})
            catalog.append(node)
            a = np.zeros(n, dtype=rc.ASSIGNMENT)
            a['role'] = [1]*len(periods[0]) + [2]*len(periods[1]) + [3]
            if station == 2: a['role'] = 5
            dd.append(d); ws.append(w); cs.append(c); assigns.append(a)
            td += len(d); tw += len(w); tc += n
        sources[str(part)] = {}
        for name, chunks in (('daily_exact.npy',dd),('weekly_observed.npy',ws),('candidate_windows.npy',cs)):
            p = directory/name; np.save(p,np.concatenate(chunks))
            sources[str(part)][name] = {'path':str(p), 'sha256':rc.sha(p)}
        p = contract/'roles'/('%03d.npy'%part); np.save(p,np.concatenate(assigns))
        hashes[str(p.relative_to(contract))] = rc.sha(p)
        roles_counts.append({'constituent':code, rc.ROLE[1]:2*len(periods[0]), rc.ROLE[2]:2*len(periods[1])})
    rc.table(panel/'node_index.csv', list(catalog[0]), catalog)
    rc.dump(panel/'source_arrays.json', sources)
    rc.dump(panel/'summary.json', {'output_hashes':{p.name:rc.sha(p) for p in panel.iterdir()}})
    rc.table(contract/'model_nodes.csv',list(selected[0]),selected)
    rc.dump(contract/'transforms.json', transforms)
    rc.table(contract/'station_exclusion_groups.csv',['station_index','reserved'],[
        {'station_index':0,'reserved':False},{'station_index':1,'reserved':False},{'station_index':2,'reserved':True}])
    rc.table(contract/'constituent_role_counts.csv',list(roles_counts[0]),roles_counts)
    hashes.update({p.name:rc.sha(p) for p in contract.iterdir() if p.is_file()})
    rc.dump(contract/'summary.json', {'status':'development_panel_contract_v2_complete','amendment':rc.AMENDMENT,
        'explicit_fold4_reserved':True,'reserved_nodes_excluded_from_context':True,'test_evaluation':False,
        'panel_index':str(panel),'output_hashes':hashes,
        'candidate_role_counts':{rc.ROLE[1]:sum(r[rc.ROLE[1]] for r in roles_counts)}})
    return contract, panel


class HistoryTests(unittest.TestCase):
    def test_vectorized_matches_daily_asof(self):
        weeks = np.arange(1800,1810)
        d,w,c = station_arrays(0,weeks)
        raw,mask,age = b.raw_lags(d,w,c)
        for i, r in enumerate(c):
            origin=int(r['origin_day'])
            for j in range(12):
                end=origin-7*(11-j)
                k=(d['day']>end-7)&(d['day']<=end)&(d['available_day']<=origin)
                expected=d['value'][k].mean() if k.any() else np.nan
                np.testing.assert_allclose(raw[i,j],expected,rtol=0,atol=1e-12,equal_nan=True)
        self.assertFalse(mask[:,-1].any())
        self.assertTrue((age==7).all())

    def test_future_observations_do_not_affect_features(self):
        d,w,c=station_arrays(0,[1800]); old=b.raw_lags(d,w,c)
        origin=int(c['origin_day'][0])
        d['value'][d['available_day']>origin]=1e9
        w['value'][w['all_days_available_at']>origin]=1e9
        new=b.raw_lags(d,w,c)
        np.testing.assert_allclose(old[0],new[0],equal_nan=True)

    def test_nonconstant_delay_rejected(self):
        d,w,c=station_arrays(0,[1800]); d['available_day'][0]+=1
        with self.assertRaises(RuntimeError): b.raw_lags(d,w,c)

    def test_missing_mask_and_imputation_limit(self):
        raw=np.array([[1.,np.nan,np.nan,np.nan,5.,np.nan,np.nan,np.nan,9.,np.nan,np.nan,np.nan]])
        x,p=b.features(raw,np.isfinite(raw),np.array([21]),4,0,10)
        np.testing.assert_allclose(x[0,:12]*10,[1,1,1,4,5,5,5,4,9,9,9,4],atol=1e-6)
        self.assertEqual(p[0],9)
        self.assertEqual(x.shape,(1,26))

    def test_zero_reference_and_inapplicable_wmape(self):
        y=np.array([0.,1.]); r=b.metrics(y,y,y,'TEMP')
        self.assertIsNone(r['mse_skill']); self.assertIsNone(r['wmape_pct'])
        self.assertEqual(b.metrics(y,y,np.zeros(2),'EC')['wmape_pct'],0)


class CampaignTests(unittest.TestCase):
    def test_prepare_and_actual_training_without_query(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); con,panel=fixture(root)
            before={p:rc.sha(p) for p in root.rglob('*') if p.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):
                s=b.prepare(con,root/'features')
                fitted=b.fit_one(root/'features',root/'models/TEMP','TEMP',1)
            self.assertEqual(fitted['models_fitted'],2)
            self.assertTrue(all(v['replay_verified'] for v in fitted['models'].values()))
            self.assertFalse(fitted['development_query_scored'])
            self.assertTrue(all(rc.sha(p)==h for p,h in before.items()))
            with np.load(root/'models/TEMP/validation_predictions.npz',allow_pickle=False) as f:
                self.assertTrue((f['records']['role']==2).all())
                self.assertTrue((f['records']['station']!=2).all())
                self.assertGreater(len(f['records']),0)
            self.assertGreater(s['training_rows'],0)
            self.assertTrue((root/'models/TEMP/ridge_pooled.joblib').is_file())
            self.assertTrue((root/'models/TEMP/random_forest_pooled.joblib').is_file())
            for code in rc.CORE[1:]:
                p=root/'models'/code;p.mkdir()
                rc.dump(p/'summary.json',{'status':'skipped_insufficient_support','constituent':code,
                    'models_fitted':0,'training_rows':0,'validation_rows':0})
            with contextlib.redirect_stdout(io.StringIO()): b.report(root/'features',root/'models',root/'report')
            self.assertEqual(rc.load(root/'report/summary.json')['fitted_model_count'],2)

    def test_preparation_counts_and_identity(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); con,panel=fixture(root)
            with contextlib.redirect_stdout(io.StringIO()): r=b.prepare(con,root/'features')
            for code in rc.CORE:
                a=np.load(root/'features'/code/'train_records.npy',allow_pickle=False)
                self.assertTrue((a['role']==1).all()); self.assertFalse((a['station']==2).any())
                self.assertEqual(len(a),r['reports'][0]['training_rows'])

    def test_protected_node_cannot_be_enabled_by_selected_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);con,panel=fixture(root)
            r=rc.rows(con/'model_nodes.csv');r[0]['station_index']='2'
            p=con/'model_nodes.csv';p.unlink();rc.table(p,list(r[0]),r)
            s=rc.load(con/'summary.json');s['output_hashes']['model_nodes.csv']=rc.sha(p)
            p=con/'summary.json';p.unlink();rc.dump(p,s)
            with self.assertRaises(RuntimeError):b.prepare(con,root/'features')

    def test_corrupt_source_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);con,panel=fixture(root)
            p=root/'ledger/000/daily_exact.npy'
            with p.open('ab') as f:f.write(b'changed')
            with self.assertRaises(RuntimeError):b.prepare(con,root/'features')

    def test_no_overwrite_and_login_execution_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);con,panel=fixture(root);(root/'exists').mkdir()
            with self.assertRaises(RuntimeError):b.prepare(con,root/'exists')
            env=os.environ.copy();env['SLURM_JOB_ID']='123';env['SLURMD_NODENAME']='login-1'
            r=subprocess.run([sys.executable,str(HERE/'src/hydrocast/train_baselines.py'),'preflight'],env=env,capture_output=True)
            self.assertNotEqual(r.returncode,0)
            self.assertIn(b'compute allocation',r.stderr)


if __name__=='__main__':unittest.main()
