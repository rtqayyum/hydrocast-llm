import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'src/hydrocast/represented_contract.py'
spec = importlib.util.spec_from_file_location('represented_contract', SOURCE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def station_set(n=8):
    stations, meta = [], []
    for i in range(n):
        stations.append({'station_index': str(i), 'station_id': 's%d' % i, 'region_id': 'pfaf4:1111',
                         'main_bas': str(100+i), 'hydrobasin_level12': str(1000+i),
                         'status': 'matched_reference_hierarchy'})
        meta.append({'wqms_id': 's%d' % i, 'hydrobasin_level12': str(1000+i),
                     'wqms_lat': str(i), 'wqms_lon': str(i+10),
                     'LINKNO': str(10000+i), 'merged_LINKNO': str(20000+i)})
    return stations, meta, ['s%d' % i for i in range(n)], np.array([4]+[0]*(n-1)), np.arange(n)


def calendar():
    return m.calendar([{'first_exact_day': '1894-08-30', 'last_exact_day': '2025-08-06'}], '2026-11-30')


def make_arrays(station, dates, future=0):
    weeks = sorted({(m.day(d)-m.ANCHOR+6)//7 for d in dates})
    w = np.zeros(len(weeks), dtype=m.WEEKLY)
    c = np.zeros(len(weeks), dtype=m.CANDIDATE)
    for k, wk in enumerate(weeks):
        end = m.ANCHOR + 7*wk
        w[k] = station, wk, 1.0 + station + (future if end > m.day('2014-12-31') else 0), 1, end-7, end
        c[k] = station, wk, end-7, 3, 7
    return w, c


def csv_file(path, records):
    m.table(path, list(records[0]), records)


def make_fixture(root, future=0):
    res = root / 'results'
    res.mkdir()
    ledger, panel, previous, diag = [res/n for n in ('ledger', 'panel', 'old', 'diag')]
    for p in (ledger, panel, previous, diag):
        p.mkdir()
    stations, meta, ids, folds, strict = station_set(7)
    stations[1]['main_bas'] = stations[0]['main_bas']
    stations[1]['region_id'] = 'pfaf4:2222'
    metadata = root / 'data/raw/full/yoda_original/original'
    metadata.mkdir(parents=True)
    csv_file(metadata/'wqms_site_info.csv', meta)
    old_folds = res/'g1_split_feasibility_3124931'
    old_folds.mkdir()
    np.savez(old_folds/'provisional_spatial_folds.npz', station_ids=np.array(ids), strict_fold=folds, strict_component=strict)
    csv_file(ledger/'station_regions.csv', stations)
    m.dump(ledger/'manifest.json', {'as_of_date': '2026-11-30', 'stations_sha256': m.sha(ledger/'station_regions.csv'),
                                  'config': {'station_buckets': 1}})
    geo = m.station_groups(stations, meta, ids, folds, strict)
    old_geo = copy.deepcopy(geo)
    for r in old_geo:
        r['reserved'] = True
        r['exclusion_component'] = 'component:000000'
    csv_file(previous/'station_exclusion_groups.csv', old_geo)
    node_rows, sources, catalog, total = [], {}, [], 0
    dates = [m.iso(m.day('2010-01-04') + 14*i) for i in range(100)]
    dates += [m.iso(m.day('2015-01-12')+7*i) for i in range(8)]
    dates += ['2020-02-03', '2025-08-04']
    for part, code in enumerate(m.CORE):
        folder = ledger/'reduced'/('%03d'%part)
        folder.mkdir(parents=True)
        ww, cc, pos = [], [], 0
        for sid in range(len(stations)):
            w, c = make_arrays(sid, dates, future=future)
            node_rows.append({'region_id': stations[sid]['region_id'], 'constituent': code,
                              'station_index': str(sid), 'station_id': ids[sid], 'partition': str(part),
                              'candidate_start': str(pos), 'candidate_stop': str(pos+len(c)),
                              'weekly_start': str(pos), 'weekly_stop': str(pos+len(w))})
            ww.append(w); cc.append(c); pos += len(w)
        sources[str(part)] = {}
        for name, chunks in (('weekly_observed.npy', ww), ('candidate_windows.npy', cc)):
            arr = np.concatenate(chunks)
            p = folder/name
            np.save(p, arr, allow_pickle=False)
            sources[str(part)][name] = {'path': str(p), 'sha256': m.sha(p), 'rows': len(arr)}
        total += pos
        catalog.append({'region_id': 'pfaf4:1111', 'constituent': code, 'first_exact_day': '1894-08-30', 'last_exact_day': '2025-08-06'})
    csv_file(panel/'node_index.csv', node_rows)
    csv_file(panel/'panel_catalog.csv', catalog)
    m.dump(panel/'source_arrays.json', sources)
    m.dump(panel/'summary.json', {'status': 'regional_panel_index_complete', 'all_source_counts_reconciled': True,
        'ledger': str(ledger), 'candidate_target_weeks': total, 'station_constituent_nodes': len(node_rows),
        'source_allowlist': ['WQP'], 'output_hashes': {p.name:m.sha(p) for p in panel.iterdir() if p.is_file()}})
    inputs = {str(p):m.sha(p) for p in (ledger/'manifest.json', metadata/'wqms_site_info.csv', old_folds/'provisional_spatial_folds.npz')}
    m.dump(previous/'input_hashes.json', inputs)
    m.dump(previous/'summary.json', {'status': 'development_panel_contract_complete', 'version': 'development-contract-v1',
        'models_trained':False, 'test_evaluation':False, 'panel_index':str(panel),
        'candidate_role_counts': {m.ROLE[5]:total},
        'output_hashes': {p.name:m.sha(p) for p in previous.iterdir() if p.is_file()}})
    m.dump(diag/'input_hashes.json', {str(p):m.sha(p) for p in (previous/'summary.json', panel/'summary.json')})
    csv_file(diag/'reservation_link_stages.csv', [{'stage':'plus_main_basin', 'components':6, 'largest_component_stations':2,
        'currently_nonreserved_cells':total*5//7, 'component_contains_explicit_fold4_stations':2,
        'component_seeded_only_by_unknown_metadata_stations':0}])
    m.dump(diag/'summary.json', {'status':'contract_diagnostics_complete', 'contract':str(previous),
        'final_closure_and_saved_counts_reproduced':True,
        'output_hashes':{p.name:m.sha(p) for p in diag.iterdir() if p.is_file()}})
    return panel, previous, diag, total


class GraphTests(unittest.TestCase):
    def test_region_not_an_edge(self):
        g = m.station_groups(*station_set())
        self.assertEqual([r['reserved'] for r in g], [True]+[False]*7)

    def test_main_basin_is_retained(self):
        a = station_set(); a[0][1]['main_bas'] = a[0][0]['main_bas']
        a[0][1]['region_id'] = 'pfaf4:9999'
        self.assertTrue(m.station_groups(*a)[1]['reserved'])

    def test_each_legacy_and_reach_link_retained(self):
        for field in ('LINKNO','merged_LINKNO','location','strict'):
            with self.subTest(field=field):
                a = station_set()
                if field == 'strict': a[4][1] = a[4][0]
                elif field == 'location':
                    for k in ('wqms_lat','wqms_lon'): a[1][1][k] = a[1][0][k]
                else: a[1][1][field] = a[1][0][field]
                self.assertTrue(m.station_groups(*a)[1]['reserved'])

    def test_transitive_links_without_region(self):
        a = station_set()
        a[0][1]['main_bas'] = a[0][0]['main_bas']
        a[1][2]['LINKNO'] = a[1][1]['LINKNO']
        g = m.station_groups(*a)
        self.assertTrue(g[2]['reserved']); self.assertFalse(g[3]['reserved'])

    def test_unknown_still_reserved(self):
        a = station_set(); a[3][1] = -1; a[4][2] = -1; a[0][3]['main_bas'] = ''
        self.assertTrue(all(r['reserved'] for r in m.station_groups(*a)[:4]))

    def test_metadata_and_fold_fail_closed(self):
        a = station_set(); a[1][1]['hydrobasin_level12'] = '999'
        with self.assertRaises(RuntimeError): m.station_groups(*a)
        a = station_set(); a[3][0] = 3
        with self.assertRaises(RuntimeError): m.station_groups(*a)


class CalendarTests(unittest.TestCase):
    def test_fixed_boundaries_preserve_old_history(self):
        c = calendar()
        self.assertEqual(c['training_target_end'], '2014-12-31')
        self.assertEqual(c['first_indexed_day'], '1894-08-30')
        self.assertEqual(c['validation_target_end'], '2019-12-31')
        self.assertEqual(m.iso(m.ANCHOR + 7*c['adaptation_first_week'] - 6), '2010-01-05')

    def test_straddling_weeks_purged(self):
        w,c = make_arrays(0, ['2014-12-29','2015-01-05','2015-01-12','2019-12-30','2020-01-06','2020-01-13'])
        self.assertEqual(m.temporal_roles(c,w,calendar()).tolist(), [1,4,2,2,4,3])

    def test_unavailable_training_validation_labels_purged(self):
        w,c = make_arrays(0, ['2014-12-29','2019-12-30'])
        w['all_days_available_at'] = [m.day('2015-01-01'),m.day('2020-01-01')]
        self.assertEqual(m.temporal_roles(c,w,calendar()).tolist(), [4,4])
        self.assertFalse(m.fit_mask(w,calendar()).any())

    def test_adaptation_is_not_fraction_of_1894_extent(self):
        c = calendar()
        self.assertEqual(c['adaptation_target_start'], '2010-01-01')
        self.assertTrue(c['split_is_fixed_calendar_not_80_10_10'])

    def test_two_year_span(self):
        self.assertTrue(m.two_year_span(m.day('2012-02-29'),m.day('2014-02-28')))
        self.assertFalse(m.two_year_span(m.day('2012-02-29'),m.day('2014-02-27')))


class BuildTests(unittest.TestCase):
    def build(self, root, future=0):
        panel, previous, diag, total = make_fixture(root, future)
        before = {p:m.sha(p) for p in root.rglob('*') if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()):
            result = m.build(root,panel,previous,diag,root/'results/new')
        self.assertTrue(all(m.sha(p)==h for p,h in before.items()))
        return result, root/'results/new', (panel,previous,diag,total)

    def test_full_build_counts_protection_and_no_input_writes(self):
        with tempfile.TemporaryDirectory() as t:
            r,out,args = self.build(Path(t))
            self.assertEqual(sum(r['candidate_role_counts'].values()),args[3])
            self.assertEqual(r['development_training_panels'],10)
            self.assertEqual(r['reserved_stations'],2)
            self.assertEqual(r['model_nodes'],50)
            self.assertFalse(r['model_ready']); self.assertFalse(r['models_trained'])
            self.assertTrue(all(int(n['station_index'])>=2 for n in m.rows(out/'model_nodes.csv')))
            for p,h in r['output_hashes'].items(): self.assertEqual(m.sha(out/p),h)
            self.assertEqual(m.load(out/'amendment.json')['explicit_fold4_stations_released'],0)

    def test_future_values_do_not_change_selection_or_transforms(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _,oa,_ = self.build(Path(a),0)
            _,ob,_ = self.build(Path(b),1e8)
            for name in ('model_nodes.csv','transforms.json','tiles.csv'):
                self.assertEqual((oa/name).read_bytes(),(ob/name).read_bytes())

    def test_existing_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); _,out,args=self.build(root)
            h=m.sha(out/'summary.json')
            with self.assertRaises(RuntimeError): m.build(root,*args[:3],out)
            self.assertEqual(h,m.sha(out/'summary.json'))

    def test_corrupt_source_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); panel,old,diag,_=make_fixture(root)
            p=root/'results/ledger/reduced/000/weekly_observed.npy'
            with p.open('ab') as f:f.write(b'changed')
            with self.assertRaises(RuntimeError),contextlib.redirect_stdout(io.StringIO()):
                m.build(root,panel,old,diag,root/'results/new')
            self.assertFalse((root/'results/new/summary.json').exists())

    def test_diagnostic_must_match_retained_pool(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); panel,old,diag,_=make_fixture(root)
            p=diag/'reservation_link_stages.csv'
            rr=m.rows(p);rr[0]['currently_nonreserved_cells']='1'; p.unlink();csv_file(p,rr)
            s=m.load(diag/'summary.json');s['output_hashes'][p.name]=m.sha(p)
            (diag/'summary.json').unlink();m.dump(diag/'summary.json',s)
            with self.assertRaises(RuntimeError):m.build(root,panel,old,diag,root/'results/new')

    def test_cli_rejects_login_node(self):
        import subprocess
        env={**os.environ,'SLURM_JOB_ID':'123','SLURMD_NODENAME':'login-1'}
        result=subprocess.run([os.sys.executable,str(SOURCE),'--root','/tmp','--panel','/tmp/a','--previous','/tmp/b',
            '--diagnostic','/tmp/c','--out','/tmp/d','--acknowledge-amendment',m.AMENDMENT],env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('compute allocation',result.stderr)

    def test_cli_requires_explicit_amendment(self):
        import subprocess
        r=subprocess.run([os.sys.executable,str(SOURCE),'--root','/tmp','--panel','/tmp/a','--previous','/tmp/b',
            '--diagnostic','/tmp/c','--out','/tmp/d'],capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('--acknowledge-amendment',r.stderr)


if __name__ == '__main__':unittest.main()
