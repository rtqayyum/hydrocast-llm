"""Exercise the submission wrapper with fake Slurm executables; submits no real jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    def setup_env(self, temp, fail=0, active=""):
        root = Path(temp) / "project"
        raw = root / "data/raw/full/yoda_original/original"
        raw.mkdir(parents=True)
        (raw / "auxiliary.zip").write_bytes(b"submission-only fixture")
        bins = Path(temp) / "bin"
        bins.mkdir()
        sb = bins / "sbatch"
        sb.write_text('''#!/usr/bin/env python3
import json,os,sys
from pathlib import Path
p=Path(os.environ['MOCK_LOG'])
rows=json.loads(p.read_text()) if p.exists() else []
rows.append(sys.argv[1:]); p.write_text(json.dumps(rows))
if len(rows)==int(os.environ.get('MOCK_FAIL','0')): sys.exit(1)
print(8100+len(rows))
''')
        sq = bins / "squeue"
        sq.write_text('#!/bin/bash\nprintf "%s\\n" "$MOCK_ACTIVE"\n')
        for f in (sb, sq):
            f.chmod(0o755)
        env = dict(os.environ, PATH=str(bins) + os.pathsep + os.environ['PATH'],
                   HC_PROJECT_ROOT=str(root), HC_PYTHON=sys.executable,
                   HC_HISTORY_CONCURRENCY='2', MOCK_LOG=str(Path(temp) / 'calls.json'),
                   MOCK_FAIL=str(fail), MOCK_ACTIVE=active, USER='synthetic')
        return root, env

    def test_dependency_chain_and_code_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root, env = self.setup_env(d)
            result = subprocess.run(['bash', str(CODE / 'scripts/submit_reference_history.sh')],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = json.loads(Path(env['MOCK_LOG']).read_text())
            self.assertEqual(len(calls), 3)
            self.assertIn('--array=0-99%2', calls[1])
            self.assertIn('--dependency=afterok:8101', calls[1])
            self.assertIn('--dependency=afterok:8102', calls[2])
            run = Path((root / 'results/reference_history_latest.txt').read_text().strip())
            self.assertEqual((run / 'code/history.py').read_bytes(), (CODE / 'src/hydrocast/history.py').read_bytes())
            self.assertEqual((run / 'jobs.txt').read_text(), 'scan 8101\ncoverage 8102\nmerge 8103\n')
            self.assertFalse((run / 'summary.json').exists())

    def test_partial_submission_is_journaled(self):
        with tempfile.TemporaryDirectory() as d:
            root, env = self.setup_env(d, fail=2)
            result = subprocess.run(['bash', str(CODE / 'scripts/submit_reference_history.sh')],
                                    env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            run = Path((root / 'results/reference_history_latest.txt').read_text().strip())
            self.assertEqual((run / 'jobs.txt').read_text(), 'scan 8101\n')
            self.assertEqual(len(json.loads(Path(env['MOCK_LOG']).read_text())), 2)

    def test_active_job_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root, env = self.setup_env(d, active='hc_refhist_scan')
            result = subprocess.run(['bash', str(CODE / 'scripts/submit_reference_history.sh')],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(Path(env['MOCK_LOG']).exists())

    def test_invalid_concurrency_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root, env = self.setup_env(d)
            env['HC_HISTORY_CONCURRENCY'] = '101'
            result = subprocess.run(['bash', str(CODE / 'scripts/submit_reference_history.sh')],
                                    env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(Path(env['MOCK_LOG']).exists())


if __name__ == '__main__':
    unittest.main()
