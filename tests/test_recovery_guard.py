"""Synthetic lock/submission tests; no real scheduler or scientific data."""
import errno
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('guard', CODE/'scripts/submit_ledger_recovery_guarded.py')
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.results = self.root/'results'
        self.results.mkdir()
        self.fd = os.open(str(self.results/'lock'), os.O_RDWR|os.O_CREAT, 0o600)

    def tearDown(self):
        os.close(self.fd)
        self.tmp.cleanup()

    def test_native_lock_remains_held(self):
        audit = {}
        G.choose_lock(self.fd, self.results, audit)
        other = os.open(str(self.results/'lock'), os.O_RDWR)
        try:
            self.assertFalse(G.try_lock(other)['acquired'])
            self.assertEqual(audit['backend'], 'directory_guard_plus_native_original_flock')
        finally:
            os.close(other)

    def test_existing_holder_not_bypassed(self):
        holder = os.open(str(self.results/'lock'), os.O_RDWR)
        try:
            fcntl.flock(holder, fcntl.LOCK_EX|fcntl.LOCK_NB)
            audit = {}
            with self.assertRaisesRegex(RuntimeError, 'remote holder'):
                G.choose_lock(self.fd, self.results, audit)
            self.assertEqual(audit['decision'], 'stop_original_path_contention')
            self.assertTrue((self.results/'lock').exists())
            self.assertEqual(list(self.results.glob('.hc_private_lock_probe_*')), [])
        finally:
            os.close(holder)

    def test_two_fresh_failures_enable_guard_backend(self):
        with patch.object(G, 'try_lock', return_value={'acquired':False, 'errno':errno.EAGAIN}):
            audit = {}
            G.choose_lock(self.fd, self.results, audit)
        self.assertEqual(len(audit['fresh_file_probes']), 2)
        self.assertEqual(audit['backend'], 'directory_guard_after_two_fresh_file_lock_failures')
        self.assertFalse(audit['remote_legacy_holder_ruled_out'])
        self.assertEqual(list(self.results.glob('.hc_private_lock_probe_*')), [])

    def test_one_fresh_success_blocks_fallback(self):
        bad = {'acquired':False, 'errno':errno.EAGAIN}
        with patch.object(G, 'try_lock', side_effect=[bad, {'acquired':True}, bad]):
            with self.assertRaisesRegex(RuntimeError, 'fresh-file lock works'):
                G.choose_lock(self.fd, self.results, {})

    def test_unexpected_errors_not_hidden(self):
        with patch.object(G, 'try_lock', return_value={'acquired':False, 'errno':errno.EBADF}):
            with self.assertRaisesRegex(RuntimeError, 'Unexpected locking error'):
                G.choose_lock(self.fd, self.results, {})

    def test_fresh_probe_does_not_touch_existing_lock(self):
        path = self.results/'lock'
        path.write_text('preserve-me')
        self.assertTrue(G.fresh_probe(self.results)['acquired'])
        self.assertEqual(path.read_text(), 'preserve-me')

    def test_jobs_block_before_submission(self):
        with patch.object(G.subprocess, 'run', return_value=subprocess.CompletedProcess([],0,'hc_weekly_reduce\n','')):
            with self.assertRaisesRegex(RuntimeError, 'already active'):
                G.check_idle(self.root)

    def test_scheduler_error_is_not_empty_queue(self):
        with patch.object(G.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, ['squeue'])):
            with self.assertRaises(subprocess.CalledProcessError):
                G.check_idle(self.root)

    def test_unrelated_jobs_allowed(self):
        with patch.object(G.subprocess, 'run', return_value=subprocess.CompletedProcess([],0,'other_project\n','')):
            G.check_idle(self.root)

    def test_existing_recovery_not_duplicated(self):
        p = self.results/'reference_ledger_recovery_latest.txt'
        p.write_text('recorded-run')
        with patch.object(G.subprocess, 'run', return_value=subprocess.CompletedProcess([],0,'','')):
            with self.assertRaisesRegex(RuntimeError, 'already registered'):
                G.check_idle(self.root)
        self.assertEqual(p.read_text(), 'recorded-run')

    def test_partial_recovery_not_duplicated(self):
        (self.results/'reference_ledger_recovery_AbCdEf').mkdir()
        with patch.object(G.subprocess, 'run', return_value=subprocess.CompletedProcess([],0,'','')):
            with self.assertRaisesRegex(RuntimeError, 'earlier recovery directory'):
                G.check_idle(self.root)

    def test_modified_launcher_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'reviewed version'):
            G.prepared_script(b'echo not-the-reviewed-launcher\n')

    @unittest.skipUnless((CODE/'scripts/submit_ledger_numeric_recovery.sh').exists(), 'Reviewed source is available in repository CI')
    def test_reviewed_body_only_changes_lock_holder(self):
        source = (CODE/'scripts/submit_ledger_numeric_recovery.sh').read_bytes()
        text = G.prepared_script(source)
        restored = text.replace('CODE="$1"', G.CODE_LINE, 1)
        # The two lock lines were immediately before the unchanged queue check.
        restored = restored.replace('ACTIVE=$(squeue', G.LOCK_LINES+'ACTIVE=$(squeue', 1)
        self.assertEqual(restored.encode(), source)
        subprocess.run(['bash','-n','-c',text], check=True)

    def test_directory_guard_competes_across_processes(self):
        guard = self.results/'.reference_ledger_portable_submit.d'
        guard.mkdir()
        cp = subprocess.run([sys.executable, '-c',
            'import pathlib,sys; pathlib.Path(sys.argv[1]).mkdir()', str(guard)], capture_output=True)
        self.assertNotEqual(cp.returncode,0)
        self.assertTrue(guard.is_dir())


if __name__ == '__main__':
    unittest.main()
