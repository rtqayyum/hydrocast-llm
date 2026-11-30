import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from hydrocast import contract_diagnostics as m


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def stations():
    main = [100, 100, 200, 300, 300, 500]
    roots = [0, 0, 0, 3, 3, 5]
    data = []
    for i in range(6):
        data.append(dict(station_index=str(i), station_id='s'+str(i),
            region_id='r'+str(0 if i < 3 else 3 if i < 5 else 5),
            strict_fold=str(4 if i == 0 else -1 if i == 3 else 0),
            strict_component=str(-1 if i == 3 else i), main_bas=str(main[i]),
            latitude=str(i), longitude=str(i),
            reservation_seed=str(i in (0, 3)), reserved=str(i != 5),
            exclusion_component='component:%06d' % roots[i]))
    return data


def fixture(root):
    contract, panel, ledger = (root / 'results' / x for x in ('contract', 'panel', 'ledger'))
    contract.mkdir(parents=True)
    ss = stations()
    metadata = [dict(wqms_id=r['station_id'], LINKNO='0', merged_LINKNO='-1') for r in ss]
    meta_path = root / 'data/raw/full/yoda_original/original/wqms_site_info.csv'
    write_csv(meta_path, metadata)
    write_csv(contract / 'station_exclusion_groups.csv', ss)
    nodes, records = [], []
    for i, r in enumerate(ss):
        start = len(records)
        for wk in (1000, 1200, 2200):
            records.append((i, wk, m.ANCHOR + 7*(wk-1), 3, 14))
        nodes.append(dict(station_index=i, station_id=r['station_id'], constituent='TEMP',
                          candidate_start=start, candidate_stop=len(records)))
    write_csv(panel / 'node_index.csv', nodes)
    path = ledger / 'reduced/000/candidate_windows.npy'
    path.parent.mkdir(parents=True)
    np.save(path, np.array(records, dtype=m.CANDIDATE), allow_pickle=False)
    arrays = {'0': {'candidate_windows.npy': dict(path=str(path), rows=len(records), sha256=m.sha(path)),
                   # These paths must never be opened.
                   'weekly_observed.npy': dict(path='/DO_NOT_READ/weekly.npy'),
                   'daily_exact.npy': dict(path='/DO_NOT_READ/daily.npy')}}
    dump(panel / 'source_arrays.json', arrays)
    dump(panel / 'summary.json', dict(status='regional_panel_index_complete', candidate_target_weeks=18,
        output_hashes={n: m.sha(panel/n) for n in ('node_index.csv', 'source_arrays.json')}))
    counts = dict(protected_or_unknown_connected_reservation=15, global_and_regional_training=1,
                  development_validation=1, development_query=1)
    write_csv(contract / 'candidate_role_counts.csv', [dict(role=k, count=v) for k, v in counts.items()])
    dump(contract / 'calendar.json', dict(train_last_week=1012, validation_last_week=1695))
    dump(contract / 'input_hashes.json', {str(meta_path): m.sha(meta_path),
                                         str(panel/'summary.json'): m.sha(panel/'summary.json')})
    dump(contract / 'summary.json', dict(status='development_panel_contract_complete',
        version='development-contract-v1', models_trained=False, test_evaluation=False,
        panel_index=str(panel), input_candidate_cells=18, candidate_role_counts=counts, reserved_stations=5,
        output_hashes={n: m.sha(contract/n) for n in ('station_exclusion_groups.csv', 'calendar.json',
            'candidate_role_counts.csv', 'input_hashes.json')}))
    return contract


class DiagnosticsTests(unittest.TestCase):
    def test_complete_diagnostic_no_value_files_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = fixture(root)
            snapshots = {p: m.sha(p) for p in root.rglob('*') if p.is_file()}
            out = root/'results/audit'
            result = m.run(contract, out)
            self.assertEqual(result['candidate_cells'], 18)
            self.assertEqual(result['reserved_cells'], 15)
            self.assertEqual([r['candidate_cells'] for r in result['attribution']], [3, 9, 6])
            for flag in ('protected_records_released', 'measurement_arrays_opened',
                         'transforms_opened_or_fitted', 'split_assignments_changed', 'models_trained'):
                self.assertIs(result[flag], False)
            self.assertEqual(snapshots, {p: m.sha(p) for p in snapshots})
            self.assertTrue((out/'calendar_capacity.csv').is_file())

    def test_existing_output_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = fixture(root)
            out = root/'results/audit'
            out.mkdir()
            marker = out/'keep'
            marker.write_text('unchanged')
            with self.assertRaisesRegex(RuntimeError, 'new sibling'):
                m.run(contract, out)
            self.assertEqual(marker.read_text(), 'unchanged')

    def test_corrupt_candidate_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = fixture(root)
            file = next(root.rglob('candidate_windows.npy'))
            with file.open('ab') as f:
                f.write(b'corruption')
            with self.assertRaisesRegex(RuntimeError, 'checksum changed'):
                m.run(contract, root/'results/audit')
            self.assertFalse((root/'results/audit').exists())

    def test_bad_current_counts_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = fixture(root)
            obj = m.load(contract/'summary.json')
            obj['reserved_stations'] = 4
            dump(contract/'summary.json', obj)
            with self.assertRaisesRegex(RuntimeError, 'Reserved station'):
                m.run(contract, root/'results/audit')

    def test_cumulative_closure_attribution(self):
        ss = stations()
        md = {r['station_id']: dict(LINKNO='0', merged_LINKNO='0') for r in ss}
        table, band, seed = m.closure_report(ss, md, np.array([2, 3, 5, 7, 11, 13]))
        self.assertEqual(table[0]['component_contains_explicit_fold4_cells'], 2)
        self.assertEqual(table[3]['component_contains_explicit_fold4_cells'], 5)
        self.assertEqual(table[4]['component_contains_explicit_fold4_cells'], 10)
        self.assertEqual(table[4]['component_seeded_only_by_unknown_metadata_cells'], 18)
        np.testing.assert_array_equal(band, [1, 1, 1, 2, 2, 0])
        self.assertEqual(seed[3], 6)

    def test_unknown_metadata_can_reserve_region_without_fold4(self):
        ss = stations()[3:5]
        for i,r in enumerate(ss):
            r['station_index'] = str(i)
            r['exclusion_component'] = 'component:000000'
        md = {r['station_id']: dict(LINKNO='', merged_LINKNO='-1') for r in ss}
        _, band, _ = m.closure_report(ss, md, np.array([2, 7]))
        np.testing.assert_array_equal(band, [2, 2])

    def test_bad_saved_closure_rejected(self):
        ss = stations()
        ss[2]['exclusion_component'] = 'component:000002'
        md = {r['station_id']: dict(LINKNO='0', merged_LINKNO='0') for r in ss}
        with self.assertRaisesRegex(RuntimeError, 'Final closure'):
            m.closure_report(ss, md, np.ones(6, dtype=np.int64))

    def test_bad_seed_annotation_rejected(self):
        ss = stations()
        ss[0]['reservation_seed'] = 'False'
        with self.assertRaisesRegex(RuntimeError, 'Seed rule'):
            m.annotate(ss)

    def test_missing_basin_seed(self):
        ss = stations()
        ss[5]['main_bas'] = ''
        ss[5]['reservation_seed'] = 'True'
        self.assertEqual(m.annotate(ss)[5], 8)

    def test_identifier_normalization(self):
        self.assertEqual(m.positive('123.0'), '123')
        self.assertIsNone(m.positive('-1'))
        self.assertIsNone(m.positive('0'))
        self.assertIsNone(m.positive('nan'))
        with self.assertRaises(RuntimeError):
            m.positive('2.5')

    def test_calendar_straddling_week(self):
        cutoff = (m.date(2014,12,31)-m.date(1970,1,1)).days
        wk = (cutoff - m.ANCHOR + 6)//7
        a = np.zeros(3, dtype=m.CANDIDATE)
        a['target_week'] = [wk-1, wk, wk+1]
        np.testing.assert_array_equal(m.temporal_bands(a, {}, True), [0, 3, 1])

    def test_early_records_retained(self):
        a = np.zeros(1, dtype=m.CANDIDATE)
        a['target_week'] = -4000
        self.assertEqual(m.temporal_bands(a, {}, True)[0], 0)

    def test_current_calendar(self):
        a = np.zeros(4, dtype=m.CANDIDATE)
        a['target_week'] = [1000,1012,1013,1700]
        np.testing.assert_array_equal(m.temporal_bands(a, dict(train_last_week=1012, validation_last_week=1695)), [0,0,1,2])

    def test_login_cli_rejected(self):
        env = dict(os.environ, SLURM_JOB_ID='123', SLURMD_NODENAME='login-1')
        p = subprocess.run([sys.executable, m.__file__, '--contract', '/none', '--out', '/none2'],
                           env=env, capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('Slurm compute node', p.stderr)


if __name__ == '__main__':
    unittest.main()
