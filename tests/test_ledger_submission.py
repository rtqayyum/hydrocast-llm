import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]


class Submission(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        results = self.root / 'results'
        results.mkdir()
        for name in ('history', 'regions'):
            (results / name).mkdir()
            (results / ('reference_' + name + '_latest.txt')).write_text(str(results / name))
        (results / 'history/summary.json').write_text(json.dumps({'status':'full_history_metadata_complete'}))
        (results / 'regions/summary.json').write_text(json.dumps({'status':'regional_presence_complete', 'history_run':str(results / 'history')}))
        binpath = self.root / 'bin'
        binpath.mkdir()
        self.log = self.root / 'submitted.txt'
        (binpath / 'squeue').write_text('#!/bin/bash\nprintf "%s\\n" "${MOCK_ACTIVE:-}"\n')
        (binpath / 'sbatch').write_text('''#!/bin/bash
set -euo pipefail
N=0
if [[ -f "$MOCK_LOG" ]]; then N=$(wc -l < "$MOCK_LOG"); fi
printf '%s\\n' "$*" >> "$MOCK_LOG"
if [[ "${MOCK_FAIL:-}" == "yes" ]]; then exit 1; fi
echo "$((80000 + N))"
''')
        for p in binpath.iterdir(): p.chmod(0o755)
        self.env = {**os.environ, 'PATH':str(binpath)+os.pathsep+os.environ['PATH'],
                    'HC_PROJECT_ROOT':str(self.root), 'HC_PYTHON':sys.executable,
                    'MOCK_LOG':str(self.log), 'USER':'synthetic_test_user'}
        self.env.pop('HC_LEDGER_RESUME_RUN', None)

    def tearDown(self): self.temp.cleanup()

    def run_script(self):
        return subprocess.run(['bash', str(CODE/'scripts/submit_reference_ledger.sh')], env=self.env,
                              capture_output=True, text=True)

    def test_syntax_every_new_shell(self):
        for name in ('scripts/submit_reference_ledger.sh','scripts/report_reference_ledger.sh','hpc/reference_ledger.sbatch'):
            subprocess.run(['bash','-n',str(CODE/name)], check=True)

    def test_chain_and_snapshot(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout+r.stderr)
        submissions = self.log.read_text().splitlines()
        self.assertEqual(len(submissions),3)
        self.assertIn('--array=0-319%32', submissions[1])
        self.assertIn('--dependency=afterok:80000', submissions[1])
        self.assertIn('--dependency=afterok:80001', submissions[2])
        out = Path((self.root/'results/reference_ledger_latest.txt').read_text().strip())
        self.assertTrue((out/'code/ledger.py').is_file())
        self.assertTrue((out/'software_SHA256SUMS.txt').is_file())
        self.assertNotIn('initialize', submissions[0])  # All source opening happens in compute prepare.

    def test_duplicate_job_blocks(self):
        self.env['MOCK_ACTIVE'] = 'hc_weekly_scan'
        r = self.run_script()
        self.assertNotEqual(r.returncode,0)
        self.assertFalse(self.log.exists())

    def test_unrelated_jobs_do_not_block(self):
        self.env['MOCK_ACTIVE'] = 'other_project'
        self.assertEqual(self.run_script().returncode,0)

    def test_invalid_concurrency_blocks(self):
        self.env['HC_LEDGER_CONCURRENCY'] = '1000'
        self.assertNotEqual(self.run_script().returncode,0)
        self.assertFalse(self.log.exists())

    def test_failed_submission_remains_inspectable(self):
        self.env['MOCK_FAIL'] = 'yes'
        r = self.run_script()
        self.assertNotEqual(r.returncode,0)
        self.assertEqual(len(self.log.read_text().splitlines()),1)
        self.assertTrue((self.root/'results/reference_ledger_latest.txt').exists())

    def test_resume_keeps_existing_snapshot(self):
        self.assertEqual(self.run_script().returncode,0)
        out = (self.root/'results/reference_ledger_latest.txt').read_text().strip()
        self.env['HC_LEDGER_RESUME_RUN'] = out
        r = self.run_script()
        self.assertEqual(r.returncode,0,r.stderr+r.stdout)
        self.assertEqual(len(self.log.read_text().splitlines()),6)

    def test_complete_run_not_resubmitted(self):
        self.assertEqual(self.run_script().returncode,0)
        out = Path((self.root/'results/reference_ledger_latest.txt').read_text().strip())
        (out/'summary.json').write_text('{}')
        self.env['HC_LEDGER_RESUME_RUN'] = str(out)
        self.assertNotEqual(self.run_script().returncode,0)
        self.assertEqual(len(self.log.read_text().splitlines()),3)


if __name__ == '__main__': unittest.main()
