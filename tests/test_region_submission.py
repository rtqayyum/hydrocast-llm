import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'project with spaces'
        self.history = self.root / 'results/reference_history_fixture'
        self.history.mkdir(parents=True)
        (self.history / 'summary.json').write_text(json.dumps({'status': 'full_history_metadata_complete'}))
        (self.history / 'stations.csv').write_text('station_id,hydrobasin_level12,hydrobasin_level4\ns,1120000010,\n')
        (self.root / 'results/reference_history_latest.txt').write_text(str(self.history) + '\n')
        self.bin = Path(self.tmp.name) / 'bin'
        self.bin.mkdir()
        self.log = Path(self.tmp.name) / 'submissions.txt'
        self.stub('squeue', '#!/bin/bash\nprintf "%s" "${MOCK_ACTIVE:-}"\n')
        self.stub('sbatch', '#!/bin/bash\nprintf "%s\\n" "$*" >> "$MOCK_LOG"\nprintf "123456;cluster\\n"\n')
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        HC_PROJECT_ROOT=str(self.root), HC_PYTHON=sys.executable,
                        MOCK_LOG=str(self.log), USER='synthetic_user')

    def stub(self, name, source):
        p = self.bin / name
        p.write_text(source)
        p.chmod(0o700)

    def submit(self):
        return subprocess.run(['bash', str(CODE / 'scripts/submit_reference_regions.sh')],
                              text=True, capture_output=True, env=self.env)

    def test_single_submission_and_snapshot(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stderr)
        r = Path((self.root / 'results/reference_regions_latest.txt').read_text().strip())
        self.assertEqual((r / 'job.txt').read_text().strip(), '123456')
        self.assertEqual((r / 'code/geography.py').read_bytes(),
                         (CODE / 'src/hydrocast/geography.py').read_bytes())
        args = self.log.read_text()
        self.assertIn('--cpus-per-task=1', args)
        self.assertIn('--mem=8G', args)
        self.assertEqual(len(args.splitlines()), 1)
        before = (self.history / 'summary.json').read_text()
        self.assertIn('full_history_metadata_complete', before)

    def test_active_job_blocks_duplicate(self):
        self.env['MOCK_ACTIVE'] = 'hc_regions\n'
        self.assertNotEqual(self.submit().returncode, 0)
        self.assertFalse(self.log.exists())

    def test_unrelated_job_untouched(self):
        self.env['MOCK_ACTIVE'] = 'other_project_training\n'
        self.assertEqual(self.submit().returncode, 0)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_incomplete_history_blocks(self):
        (self.history / 'summary.json').write_text(json.dumps({'status': 'failed'}))
        self.assertNotEqual(self.submit().returncode, 0)
        self.assertFalse(self.log.exists())

    def test_failed_scheduler_does_not_set_latest(self):
        self.stub('sbatch', '#!/bin/bash\nexit 1\n')
        self.assertNotEqual(self.submit().returncode, 0)
        self.assertFalse((self.root / 'results/reference_regions_latest.txt').exists())


if __name__ == '__main__':
    unittest.main()
