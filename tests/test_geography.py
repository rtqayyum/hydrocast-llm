import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from hydrocast import geography as g


def make_dbf(records, fields=None):
    fields = fields or [(x, 15) for x in g.REFERENCE_FIELDS]
    header_size = 32 + 32 * len(fields) + 1
    row_size = 1 + sum(size for _, size in fields)
    header = bytearray(32)
    header[0] = 3
    struct.pack_into('<IHH', header, 4, len(records), header_size, row_size)
    result = bytearray(header)
    for name, size in fields:
        field = bytearray(32)
        field[:len(name)] = name.encode('ascii')
        field[11] = ord('N')
        field[16] = size
        result.extend(field)
    result.extend(b'\r')
    for row in records:
        result.extend(b' ')
        for name, size in fields:
            text = str(row.get(name, ''))
            if len(text) > size:
                raise ValueError(text)
            result.extend(text.rjust(size).encode('ascii'))
    result.extend(b'\x1a')
    return bytes(result)


H1 = '1120000010'
H2 = '2120000020'
REF1 = {'HYBAS_ID': H1, 'PFAF_ID': '123456789012', 'MAIN_BAS': H1,
        'NEXT_DOWN': 0, 'NEXT_SINK': H1, 'ENDO': 0, 'COAST': 0, 'SORT': 1}
REF2 = {'HYBAS_ID': H2, 'PFAF_ID': '234567890123', 'MAIN_BAS': H2,
        'NEXT_DOWN': 0, 'NEXT_SINK': H2, 'ENDO': 1, 'COAST': 0, 'SORT': 2}


class DBFTests(unittest.TestCase):
    def test_hierarchy_not_hybas_prefix(self):
        self.assertEqual(g.region_from_reference(H1, REF1['PFAF_ID']), 'pfaf4:1234')
        self.assertNotEqual(H1[:4], '1234')

    def test_exact_integer_decimal(self):
        self.assertEqual(g.integer('1120000010.0'), int(H1))
        self.assertEqual(g.integer('1.12E9'), 1120000000)
        self.assertIsNone(g.integer('NaN', allow_missing=True))
        for value in ('-1', '1.2', 'inf', 'NaN', ''):
            with self.assertRaises(RuntimeError):
                g.integer(value)

    def test_wrong_level_or_lake_rejected(self):
        for value in ('1040000010', '1120000011', '1234'):
            with self.assertRaises(RuntimeError):
                g.region_from_reference(value, REF1['PFAF_ID'])

    def test_wrong_pfaf_and_continent_rejected(self):
        for value in ('1234', '023456789012', '234567890123'):
            with self.assertRaises(RuntimeError):
                g.region_from_reference(H1, value)

    def test_dbf_lookup_and_full_hash(self):
        data = make_dbf([REF1, REF2])
        result, meta = g.read_dbf(io.BytesIO(data), {H1})
        self.assertEqual(set(result), {H1})
        self.assertEqual(result[H1]['main_bas'], int(H1))
        self.assertEqual(meta['sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual(meta['bytes_read'], len(data))

    def test_duplicate_reference_id(self):
        with self.assertRaisesRegex(RuntimeError, 'Duplicate'):
            g.read_dbf(io.BytesIO(make_dbf([REF1, REF1])), {H1})

    def test_truncated_dbf(self):
        with self.assertRaisesRegex(RuntimeError, 'Truncated'):
            g.read_dbf(io.BytesIO(make_dbf([REF1])[:-12]), {H1})

    def test_bad_header_type(self):
        data = bytearray(make_dbf([REF1]))
        data[0] = 0x30
        with self.assertRaisesRegex(RuntimeError, 'Unsupported'):
            g.read_dbf(io.BytesIO(data), {H1})

    def test_missing_fields(self):
        with self.assertRaisesRegex(RuntimeError, 'Missing basin'):
            g.read_dbf(io.BytesIO(make_dbf([REF1], [('HYBAS_ID', 15)])), {H1})

    def test_deleted_record_not_mapped(self):
        data = bytearray(make_dbf([REF1]))
        offset = struct.unpack_from('<H', data, 8)[0]
        data[offset] = ord('*')
        result, meta = g.read_dbf(io.BytesIO(data), {H1})
        self.assertFalse(result)
        self.assertEqual(meta['deleted_records'], 1)

    def test_unexpected_tail(self):
        with self.assertRaisesRegex(RuntimeError, 'trailing bytes'):
            g.read_dbf(io.BytesIO(make_dbf([REF1]) + b'unexpected'), {H1})

    def test_recognized_source_names(self):
        self.assertTrue(g.is_reference('auxiliary/HydroATLAS/BasinATLAS_v10_lev12.dbf'))
        self.assertTrue(g.is_reference('hybas_af_lev12_v1c.dbf'))
        for name in ('RiverATLAS_v10.dbf', 'hybas_lake_af_lev12_v1c.dbf',
                     'hybas_af_lev04_v1c.dbf', 'data.csv'):
            self.assertFalse(g.is_reference(name))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root / 'data/raw/full/yoda_original/original'
        self.history = self.root / 'results/history_test'
        self.out = self.root / 'results/geography_test'
        self.raw.mkdir(parents=True)
        self.history.mkdir(parents=True)
        self.out.mkdir()
        self.archive = self.raw / 'auxiliary.zip'
        self.make_archive()
        self.make_history()

    def make_archive(self, records=None, include=True):
        with zipfile.ZipFile(self.archive, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('auxiliary/combined_wqms_dataset.csv', 'metadata only; never opened by mapping\n')
            if include:
                z.writestr('auxiliary/HydroATLAS/BasinATLAS_v10_lev12.dbf',
                           make_dbf([REF1, REF2] if records is None else records))
            z.writestr('auxiliary/HydroATLAS/other.gdb/a.gdbtable', b'unsupported storage')

    def make_history(self):
        stations = [dict(station_id='s1', hydrobasin_level12=H1, hydrobasin_level4=''),
                    dict(station_id='s2', hydrobasin_level12=H2, hydrobasin_level4=''),
                    dict(station_id='s3', hydrobasin_level12='', hydrobasin_level4='')]
        g.write_csv(self.history / 'stations.csv', list(stations[0]), stations)
        stat = self.archive.stat()
        with zipfile.ZipFile(self.archive) as z:
            item = z.getinfo('auxiliary/combined_wqms_dataset.csv')
        g.dump(self.history / 'manifest.json', {
            'version': 'history-v1', 'codes': ['TEMP', 'EC'], 'metadata_hashes': {},
            'stations_sha256': g.sha(self.history / 'stations.csv'),
            'config': {'raw_directory': str(self.raw.relative_to(self.root))},
            'source': {'path': str(self.archive), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                       'member': item.filename, 'member_crc32': item.CRC, 'member_bytes': item.file_size}})
        g.dump(self.history / 'summary.json', {'status': 'full_history_metadata_complete', 'source_member_sha256': 'synthetic'})
        g.dump(self.history / 'scan.json', {'source_member_sha256': 'synthetic', 'shards': [{'sha256': 'a'}, {'sha256': 'b'}]})
        for index, code in enumerate(['TEMP', 'EC']):
            folder = self.history / 'coverage' / ('%03d' % index)
            folder.mkdir(parents=True, exist_ok=True)
            data = []
            for i, s in enumerate(stations):
                data.append(dict(station_index=i, **s, constituent=code, first_raw_date='1894-08-30',
                                 last_raw_date='2025-12-15', distinct_raw_days=4, occupied_weeks=3,
                                 raw_days_before_1980=2))
            g.write_csv(folder / 'station_support.csv', list(data[0]), data)
            g.dump(folder / 'summary.json', {'constituent': code, 'input_sha256': ['a', 'b'][index],
                'stations': 3, 'distinct_station_days': 12, 'occupied_station_weeks': 9,
                'output_hashes': {'station_support.csv': g.sha(folder / 'station_support.csv')}})

    def test_complete_pipeline_no_values_no_date_cutoff(self):
        self.assertEqual(g.run(self.root, self.history, self.out), 0)
        summary = g.load(self.out / 'summary.json')
        self.assertEqual(summary['level4_pfaff_regions'], 2)
        self.assertEqual(summary['station_mapping_counts']['missing_level12'], 1)
        self.assertFalse(summary['numeric_observations_loaded'])
        self.assertFalse(summary['hydrobasin_level4_published_ids_assigned'])
        self.assertFalse(summary['connected_holdouts_constructed'])
        results = list(g.rows(self.out / 'region_constituent_presence.csv'))
        self.assertEqual(sum(int(r['occupied_station_weeks']) for r in results), 18)
        self.assertTrue(all(r['first_raw_date'] == '1894-08-30' for r in results))
        self.assertIn('UNMAPPED', {r['region_id'] for r in results})

    def test_incomplete_lookup_is_explicit(self):
        self.make_archive([REF1])
        self.make_history()
        self.assertEqual(g.run(self.root, self.history, self.out), 2)
        self.assertEqual(g.load(self.out / 'unmatched_basin_ids.json'), [H2])

    def test_absent_supported_reference_has_inventory(self):
        self.make_archive(include=False)
        self.make_history()
        with self.assertRaisesRegex(RuntimeError, 'No supported'):
            g.run(self.root, self.history, self.out)
        self.assertTrue((self.out / 'reference_inventory.json').is_file())

    def test_modified_station_file_is_rejected(self):
        with (self.history / 'stations.csv').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(RuntimeError, 'registry changed'):
            g.run(self.root, self.history, self.out)

    def test_modified_coverage_is_rejected(self):
        with (self.history / 'coverage/000/station_support.csv').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(RuntimeError, 'support changed'):
            g.run(self.root, self.history, self.out)

    def test_conflicting_extra_reference_is_rejected(self):
        second = dict(REF1, PFAF_ID='143456789012')
        (self.raw / 'hybas_af_lev12_v1c.dbf').write_bytes(make_dbf([second]))
        with self.assertRaisesRegex(RuntimeError, 'Conflicting'):
            g.run(self.root, self.history, self.out)

    def test_reusing_output_is_rejected(self):
        g.run(self.root, self.history, self.out)
        with self.assertRaisesRegex(RuntimeError, 'new output'):
            g.run(self.root, self.history, self.out)

    def test_malformed_zip_reference_rejected(self):
        with zipfile.ZipFile(self.raw / 'extra.zip', 'w') as z:
            z.writestr('../BasinATLAS_lev12.dbf', make_dbf([REF1]))
        with self.assertRaisesRegex(RuntimeError, 'Unsafe'):
            g.run(self.root, self.history, self.out)

    def test_wrong_alignment_rejected_even_valid_hash(self):
        path = self.history / 'coverage/000/station_support.csv'
        data = list(g.rows(path))
        data[0]['station_id'] = 'wrong'
        g.write_csv(path, list(data[0]), data)
        summary = g.load(path.parent / 'summary.json')
        summary['output_hashes'][path.name] = g.sha(path)
        g.dump(path.parent / 'summary.json', summary)
        with self.assertRaisesRegex(RuntimeError, 'alignment'):
            g.run(self.root, self.history, self.out)


if __name__ == '__main__':
    unittest.main()
