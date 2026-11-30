"""Regression tests for the real v1 serialization failure and scan reuse."""
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("numeric_recovery", ROOT / "scripts/ledger_numeric_recovery.py")
REC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REC)


def apply_new_block(texts, expected):
    # Exact production replacement block, without the outer function indentation.
    import textwrap
    df = pd.DataFrame({"numeric_value": texts, "record_ordinal": range(1, len(texts)+1),
                       "raw_obs": [str(x) for x in expected]})
    ns = {"np": np, "pd": pd, "json": json, "df": df, "v": np.array(expected, dtype=np.float64)}
    exec(textwrap.dedent(REC.NEW), ns)
    return ns["df"]["numeric_value"].to_numpy()


class NumericRegression(unittest.TestCase):
    def test_real_failure_not_tolerance_relaxation(self):
        v = pd.to_numeric(pd.Series(["0.0007", "0.0021"])).to_numpy(dtype=np.float64)
        cache = [format(x, ".17g") for x in v]
        legacy = pd.to_numeric(pd.Series(cache)).to_numpy()
        self.assertFalse(np.allclose(v, legacy, rtol=1e-14, atol=0))
        self.assertTrue(np.array_equal(apply_new_block(cache, v), v))

    def test_random_finite_binary64_roundtrips(self):
        rng = np.random.default_rng(90210)
        v = np.concatenate([rng.normal(size=10000) * 10.**rng.integers(-290, 290, 10000),
                            [0., -0., np.nextafter(0., 1.), np.finfo(float).max]])
        cache = [format(float(x), ".17g") for x in v]
        actual = apply_new_block(cache, v)
        np.testing.assert_array_equal(actual.view(np.uint64), v.view(np.uint64))

    def test_empty_nan_and_infinities(self):
        v = [np.nan, np.inf, -np.inf, 0.]
        actual = apply_new_block(["", "inf", "-inf", "0"], v)
        self.assertTrue(np.array_equal(actual, v, equal_nan=True))

    def test_changed_cache_still_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "after round-trip decoding"):
            apply_new_block(["0.0008"], [0.0007])

    def test_even_one_ulp_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "after round-trip decoding"):
            apply_new_block([format(np.nextafter(0.0007, 1.), ".17g")], [0.0007])

    def test_invalid_cache_not_silently_coerced(self):
        with self.assertRaises(ValueError):
            apply_new_block(["damaged"], [np.nan])

    def test_previous_small_allowed_drift_eliminated(self):
        values = np.arange(1, 1000, dtype=float) / 10000
        texts = [format(x, ".17g") for x in values]
        old = pd.to_numeric(pd.Series(texts)).to_numpy()
        changed = (old != values) & np.isclose(old, values, rtol=1e-14, atol=0)
        self.assertTrue(changed.any())
        i = int(np.flatnonzero(changed)[0])
        self.assertEqual(apply_new_block([texts[i]], [values[i]])[0], values[i])

    def test_task_array_compression(self):
        self.assertEqual(REC.array_expression([8, 2, 0, 1, 8]), "0-2,8")
        with self.assertRaises(RuntimeError):
            REC.array_expression([])

    def test_source_guard(self):
        with self.assertRaisesRegex(RuntimeError, "reviewed v1 blob"):
            REC.corrected(b"altered source")


class ActualSourceIntegration(unittest.TestCase):
    def setUp(self):
        from hydrocast import ledger as legacy
        import test_ledger as fixture
        self.L, self.fixture = legacy, fixture
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.h, self.g, self.parent, self.cfg = fixture.make_fixture(self.root)
        (self.parent / "code").mkdir()
        source = (ROOT / "src/hydrocast/ledger.py").read_bytes()
        (self.parent / "code/ledger.py").write_bytes(source)
        (self.parent / "code/config.json").write_bytes(self.cfg.read_bytes())
        (self.parent / "code/run.sbatch").write_bytes((ROOT / "hpc/reference_ledger.sbatch").read_bytes())
        # Small decimal samples in the actual pipeline fixture, not a mocked classifier.
        raw = self.root / "data/raw/full/yoda_original/original/auxiliary.zip"
        import zipfile
        with zipfile.ZipFile(raw) as z:
            contents = {n: z.read(n) for n in z.namelist()}
        member = "auxiliary/combined_wqms_dataset.csv"
        content = contents[member].replace(b",1.2,mg/L,", b",0.0007,mg/L,")
        self.assertNotEqual(content, contents[member])
        contents[member] = content
        with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for n, b in contents.items(): z.writestr(n, b)
        with zipfile.ZipFile(raw) as z: info = z.getinfo(member)
        hm = legacy.load(self.h / "manifest.json")
        hm["source"].update(bytes=raw.stat().st_size, mtime_ns=raw.stat().st_mtime_ns,
                            member_bytes=info.file_size, member_crc32=info.CRC)
        legacy.dump(self.h / "manifest.json", hm)
        hs = legacy.load(self.h / "scan.json")
        hs["source_member_sha256"] = hashlib.sha256(content).hexdigest()
        legacy.dump(self.h / "scan.json", hs)
        self.old = runpy.run_path(str(self.parent / "code/ledger.py"))
        self.old["initialize"](self.root, self.h, self.g, self.parent, self.cfg)
        self.old["scan"](self.parent)
        (self.parent / "history_run.txt").write_text(str(self.h) + "\n")
        (self.parent / "regions_run.txt").write_text(str(self.g) + "\n")
        (self.parent / "source_revision.txt").write_text("synthetic-test-source\n")
        (self.parent / "software_SHA256SUMS.txt").write_text(
            "".join(REC.sha(p) + "  " + str(p) + "\n" for p in sorted((self.parent / "code").iterdir())))
        self.out = self.root / "results/recovery"
        self.out.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def run_recovery(self):
        with self.assertRaisesRegex(RuntimeError, "Cached numeric value mismatch"):
            self.old["reduce_partition"](self.parent, 3)
        self.old["reduce_partition"](self.parent, 0)
        original_hashes = {p.relative_to(self.parent).as_posix(): REC.sha(p)
                           for p in self.parent.rglob("*") if p.is_file() and "__pycache__" not in str(p)}
        REC.fork(self.root, self.parent, self.out, ROOT)
        current = runpy.run_path(str(self.out / "code/ledger.py"))
        # Do NOT call scan(): recovery must consume the completed parent's shards.
        for i in range(4): current["reduce_partition"](self.out, i)
        current["merge"](self.out)
        for rel, digest in original_hashes.items():
            self.assertEqual(REC.sha(self.parent / rel), digest)
        return current

    def test_existing_scan_recovery_end_to_end(self):
        current = self.run_recovery()
        s = current["load"](self.out / "summary.json")
        self.assertEqual(s["numeric_cache_policy"], REC.POLICY)
        daily = np.load(self.out / "reduced/003/daily_exact.npy")
        np.testing.assert_array_equal(daily["value"], np.full(len(daily), 0.0007))
        self.assertEqual(s["observed_weekly_values"], 72)
        self.assertFalse(s["new_training"])
        self.assertEqual(len(list((self.out / "raw").iterdir())), 0)
        self.assertEqual(current["load"](self.out / "numeric_recovery.json")["all_partitions_rebuilt"], 4)

    def test_fresh_snapshot_corrected_pipeline(self):
        fresh = self.root / "results/fresh"
        fresh.mkdir()
        (fresh / "code").mkdir()
        REC.write_corrected(ROOT / "src/hydrocast/ledger.py", fresh / "code/ledger.py")
        current = runpy.run_path(str(fresh / "code/ledger.py"))
        current["initialize"](self.root, self.h, self.g, fresh, self.cfg)
        current["scan"](fresh)
        for i in range(4): current["reduce_partition"](fresh, i)
        current["merge"](fresh)
        self.assertEqual(current["load"](fresh / "summary.json")["numeric_cache_policy"], REC.POLICY)

    def test_changed_raw_shard_rejected(self):
        REC.fork(self.root, self.parent, self.out, ROOT)
        current = runpy.run_path(str(self.out / "code/ledger.py"))
        with (self.parent / "raw/003.csv.gz").open("ab") as f: f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "shard changed"):
            current["reduce_partition"](self.out, 3)

    def test_parent_manifest_mutation_rejected(self):
        REC.fork(self.root, self.parent, self.out, ROOT)
        with (self.parent / "manifest.json").open("a") as f: f.write("\n")
        current = runpy.run_path(str(self.out / "code/ledger.py"))
        with self.assertRaisesRegex(RuntimeError, "Changed input"):
            current["reduce_partition"](self.out, 0)

    def test_recovery_submission_chain(self):
        import os
        import subprocess
        import sys
        binpath = self.root / "bin"
        binpath.mkdir()
        log = self.root / "submitted.txt"
        (binpath / "squeue").write_text('#!/bin/bash\nprintf "%s\\n" "${MOCK_ACTIVE:-}"\n')
        (binpath / "sbatch").write_text('''#!/bin/bash
set -euo pipefail
N=0
if [[ -f "$MOCK_LOG" ]]; then N=$(wc -l < "$MOCK_LOG"); fi
printf '%s\\n' "$*" >> "$MOCK_LOG"
echo "$((81000 + N))"
''')
        for p in binpath.iterdir(): p.chmod(0o755)
        env = {**os.environ, "PATH": str(binpath) + os.pathsep + os.environ["PATH"],
               "HC_PROJECT_ROOT": str(self.root), "HC_PYTHON": sys.executable,
               "HC_LEDGER_RECOVERY_PARENT": str(self.parent), "HC_LEDGER_CONCURRENCY": "32",
               "MOCK_LOG": str(log), "USER": "synthetic_test"}
        script = ROOT / "scripts/submit_ledger_numeric_recovery.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = log.read_text().splitlines()
        self.assertEqual(len(calls), 3)
        self.assertNotIn(" prepare", "\n".join(calls))
        self.assertIn("--dependency=afterok:81000", calls[1])
        self.assertIn("--dependency=afterok:81001", calls[2])
        env["MOCK_ACTIVE"] = "hc_weekly_pilot"
        result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(log.read_text().splitlines()), 3)

    def test_completed_merge_not_recovered_silently(self):
        (self.parent / "summary.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "already merged"):
            REC.fork(self.root, self.parent, self.out, ROOT)

    def test_different_failure_requires_review(self):
        (self.parent / "failure_reduce_3.json").write_text(json.dumps({"error": "different"}))
        with self.assertRaisesRegex(RuntimeError, "Different parent failure"):
            REC.fork(self.root, self.parent, self.out, ROOT)


if __name__ == "__main__":
    unittest.main()
