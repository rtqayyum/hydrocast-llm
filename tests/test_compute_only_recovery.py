"""Compute orchestration tests with synthetic reducers, no Git and no real archive."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'hpc/recover_ledger_compute_only.sbatch'
PINS = {
    'scripts/ledger_numeric_recovery.py': 'abb4275faeb8bfcdfc0544fd3c80445f17b33b56',
    'src/hydrocast/ledger.py': '20195c3aa60b3c683a4a80440ac7b4da71451bca',
}


def blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0' + data).hexdigest()


FAKE_LEDGER = '''import json, os, sys
from pathlib import Path
r = Path(sys.argv[sys.argv.index('--run')+1])
action = sys.argv[1]
if action == 'reduce':
    i = int(sys.argv[sys.argv.index('--index')+1])
    if str(i) == os.environ.get('FAIL_PARTITION'):
        raise RuntimeError('synthetic reduction failure')
    for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        assert os.environ[name] == '1'
    out = r / 'reduced' / str(i)
    out.mkdir()
    (out / 'summary.json').write_text(json.dumps({'index':i}))
elif action == 'merge':
    if os.environ.get('FAIL_MERGE') == '1':
        raise RuntimeError('synthetic merge failure')
    assert len(list((r / 'reduced').glob('*/summary.json'))) == 6
    (r / 'summary.json').write_text(json.dumps({'status':'synthetic_complete'}))
    (r / 'core_reconstruction.csv').write_text('constituent,rows\\nTEMP,6\\n')
else:
    raise RuntimeError('The source scan must not be called')
'''
FORK_HELPER = '''import json, os, sys
from pathlib import Path
p = Path(sys.argv[sys.argv.index('--parent')+1])
r = Path(sys.argv[sys.argv.index('--out')+1])
assert sys.argv[1] == 'fork'
assert not list(r.iterdir())
(r / 'code').mkdir()
(r / 'reduced').mkdir()
(r / 'code' / 'ledger.py').write_text({ledger!r})
(r / 'code' / 'config.json').write_text('{{}}')
(r / 'manifest.json').write_text('{{}}')
(r / 'scan.json').write_text('{{}}')
a = {{'pilot_indices':[0,2], 'remaining_indices':[1,3,4,5],
     'all_partitions_rebuilt':6, 'parent_run':str(p),
     'raw_archive_rescanned':False, 'raw_shards_rewritten':False,
     'parent_modified':False, 'old_derived_outputs_imported':False,
     'eligibility_or_date_policy_changed':False}}
if os.environ.get('BAD_INDICES') == '1':
    a['remaining_indices'].append(2)
(r / 'numeric_recovery.json').write_text(json.dumps(a))
'''.format(ledger=FAKE_LEDGER)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.parent = self.root / 'results/reference_ledger_tr5cCD'
        (self.parent / 'raw').mkdir(parents=True)
        (self.parent / 'raw/immutable.csv').write_text('original,raw,values\n')
        (self.parent / 'code').mkdir()
        codefile = self.parent / 'code/ledger.py'
        codefile.write_text('# preserved historical source\n')
        digest = hashlib.sha256(codefile.read_bytes()).hexdigest()
        (self.parent / 'software_SHA256SUMS.txt').write_text(digest + '  ' + str(codefile) + '\n')
        self.code = self.root / '.code/ledger-numeric-fix-v1'
        (self.code / 'scripts').mkdir(parents=True)
        (self.code / 'src/hydrocast').mkdir(parents=True)
        (self.code / 'scripts/ledger_numeric_recovery.py').write_text(FORK_HELPER)
        (self.code / 'src/hydrocast/ledger.py').write_bytes(codefile.read_bytes())
        # Only this synthetic copy substitutes fixture fingerprints.
        # The production batch has hard-coded reviewed source fingerprints.
        source = SCRIPT.read_text()
        for relative, original in PINS.items():
            self.assertEqual(source.count(original), 1)
            source = source.replace(original, blob((self.code / relative).read_bytes()), 1)
        self.script = self.root / 'job.sbatch'
        self.script.write_text(source)
        venv = self.root / '.venv-ml-cpu-py39/bin'
        venv.mkdir(parents=True)
        (venv / 'python').symlink_to(sys.executable)
        self.binpath = self.root / 'mockbin'
        self.binpath.mkdir()
        # A restricted PATH really has no git, module command, pip, or network client.
        for command in ('bash', 'hostname', 'sha256sum', 'mkdir', 'cp', 'cat', 'tail'):
            executable = shutil.which(command)
            self.assertIsNotNone(executable)
            (self.binpath / command).symlink_to(executable)
        self.assertIsNone(shutil.which('git', path=str(self.binpath)))
        import fcntl
        self.lock = (self.root / 'results/.reference_ledger_submit.lock').open('w')
        self.lock.write('old coordination file; preserve\n'); self.lock.flush()
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ['reference_ledger_latest.txt', 'reference_ledger_recovery_latest.txt']:
            (self.root / 'results' / name).write_text('unchanged prior pointer\n')
        self.snapshot = {str(p):p.read_bytes() for p in (self.root / 'results').rglob('*') if p.is_file()}
        self.env = dict(os.environ, PATH=str(self.binpath), HC_PROJECT_ROOT=str(self.root),
                        SLURM_JOB_ID='12345', SLURMD_NODENAME='cn117',
                        SLURM_JOB_NUM_NODES='1', SLURM_CPUS_PER_TASK='8')
        self.out = self.root / 'results/reference_ledger_compute_12345'

    def tearDown(self):
        self.lock.close()
        self.tmp.cleanup()

    def run_job(self):
        return subprocess.run(['/bin/bash', str(self.script)], env=self.env, text=True,
                              capture_output=True, timeout=15)

    def assertPreserved(self):
        for path, data in self.snapshot.items():
            self.assertEqual(Path(path).read_bytes(), data)

    def test_no_git_complete_parent_lock_and_pointers_preserved(self):
        r = self.run_job()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('CODE_VERIFIED_WITHOUT_GIT', r.stdout)
        self.assertIn('COMPUTE_LEDGER_RECOVERY_COMPLETE', r.stdout)
        self.assertEqual(len(list((self.out / 'reduced').glob('*/summary.json'))), 6)
        self.assertPreserved()

    def test_missing_slurm_context(self):
        self.env.pop('SLURM_JOB_ID')
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertFalse(self.out.exists())
        self.assertPreserved()

    def test_login_node_rejected(self):
        self.env['SLURMD_NODENAME'] = 'login-1'
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertFalse(self.out.exists())

    def test_multinode_rejected(self):
        self.env['SLURM_JOB_NUM_NODES'] = '2'
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertFalse(self.out.exists())

    def test_modified_helper_rejected_before_execution(self):
        p = self.code / 'scripts/ledger_numeric_recovery.py'
        p.write_text(p.read_text() + '\nraise RuntimeError("MUST NOT EXECUTE")\n')
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('Source fingerprint mismatch', r.stderr)
        self.assertNotIn('MUST NOT EXECUTE', r.stderr)
        self.assertFalse(self.out.exists())

    def test_modified_ledger_rejected(self):
        (self.code / 'src/hydrocast/ledger.py').write_text('changed')
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('Source fingerprint mismatch', r.stderr)
        self.assertFalse(self.out.exists())

    def test_missing_source_rejected(self):
        (self.code / 'scripts/ledger_numeric_recovery.py').unlink()
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('Missing file', r.stderr)
        self.assertFalse(self.out.exists())

    def test_source_symlink_rejected(self):
        p = self.code / 'src/hydrocast/ledger.py'
        p.unlink()
        p.symlink_to(self.parent / 'code/ledger.py')
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('unexpected symlink', r.stderr)
        self.assertFalse(self.out.exists())

    def test_changed_parent_software_rejected(self):
        (self.parent / 'code/ledger.py').write_text('changed')
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertFalse(self.out.exists())

    def test_pilot_failure_stops_remaining_and_merge(self):
        self.env['FAIL_PARTITION'] = '2'
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.out / 'summary.json').exists())
        self.assertFalse((self.out / 'reduce_1.out').exists())
        self.assertIn('synthetic reduction failure', r.stderr)
        self.assertPreserved()

    def test_remaining_failure_stops_merge(self):
        self.env['FAIL_PARTITION'] = '4'
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.out / 'summary.json').exists())
        self.assertPreserved()

    def test_duplicate_output_is_never_overwritten(self):
        self.assertEqual(self.run_job().returncode, 0)
        before = (self.out / 'summary.json').read_bytes()
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertEqual((self.out / 'summary.json').read_bytes(), before)

    def test_cpu_count_caps_worker_count(self):
        self.env['SLURM_CPUS_PER_TASK'] = '1'
        r = self.run_job()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.out / 'workers.txt').read_text().strip(), '1')

    def test_malformed_partition_schedule_stops(self):
        self.env['BAD_INDICES'] = '1'
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertFalse((self.out / 'reduce_0.out').exists())

    def test_merge_failure_visible(self):
        self.env['FAIL_MERGE'] = '1'
        r = self.run_job()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('synthetic merge failure', r.stderr)
        self.assertNotIn('COMPUTE_LEDGER_RECOVERY_COMPLETE', r.stdout)

    def test_syntax_and_directives(self):
        subprocess.run(['/bin/bash', '-n', str(SCRIPT)], check=True)
        source = SCRIPT.read_text()
        self.assertIn('#SBATCH --dependency=singleton', source)
        self.assertIn('#SBATCH --no-requeue', source)
        self.assertNotIn('$(git ', source)
        self.assertNotIn('flock ', source)


if __name__ == '__main__':
    unittest.main(verbosity=2)
