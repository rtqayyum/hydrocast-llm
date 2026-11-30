import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "hpc/a1_parallel_stage.py").exists():
    STAGE = ROOT / "hpc/a1_parallel_stage.py"
    SHELL = ROOT / "scripts/submit_a1_parallel_400.sh"
else:
    STAGE = Path(__file__).with_name("a1_parallel_stage.py")
    SHELL = Path(__file__).with_name("submit_a1_parallel_400.sh")
spec = importlib.util.spec_from_file_location("a1_parallel_tested", STAGE)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "results").mkdir()
        (self.root / "logs").mkdir()
        self.env = patch.dict(os.environ, {
            "HC_PROJECT_ROOT": str(self.root), "SLURM_JOB_ID": "100",
            "SLURMD_NODENAME": "cn-test", "SLURM_JOB_NUM_NODES": "1",
            "SLURM_CPUS_PER_TASK": "4",
        })
        self.env.start()
        self.cwd = Path.cwd()
        self.calls = []
        self.patches = [patch.object(stage, "fetch_sources", self.fetch),
                        patch.object(stage, "call", self.call),
                        patch.object(stage, "verify_code", lambda run: None)]
        for p in self.patches: p.start()
        self.run = self.root / "results/reference_training_a1_parallel_100"
        self.contract = self.root / "results/reference_contract_a1_parallel_100"

    def tearDown(self):
        os.chdir(self.cwd)
        for p in reversed(self.patches): p.stop()
        self.env.stop()
        self.tmp.cleanup()

    def fetch(self, folder):
        folder.mkdir()
        for name in stage.SOURCES: (folder / name).write_text("# fixture\n")

    def call(self, script, *args):
        args = [str(x) for x in args]
        self.calls.append((Path(script).name, args))
        if Path(script).name == "represented_contract.py":
            out = Path(args[args.index("--out") + 1]); out.mkdir()
            stage.save(out / "summary.json", {"status": "fixture_contract"})
        elif args[0] == "prepare":
            out = Path(args[args.index("--out") + 1]); out.mkdir()
            stage.save(out / "summary.json", {
                "status": "baseline_features_complete", "full_eligible_training_used": True,
                "query_targets_materialized": False, "training_rows": 100, "validation_rows": 20})
        elif args[0] == "fit":
            out = Path(args[args.index("--out") + 1]); out.mkdir()
            stage.save(out / "summary.json", {"status": "baseline_training_complete"})
        elif args[0] == "report":
            out = Path(args[args.index("--out") + 1]); out.mkdir()
            stage.save(out / "summary.json", {"status": "fixture_report"})
            (out / "validation_metrics.csv").write_text("model,mae\nridge,1\n")

    def prepare(self):
        stage.execute("prepare", "self")

    def fit(self, index):
        os.environ.update(SLURM_JOB_ID=str(200 + index), SLURM_ARRAY_JOB_ID="200",
                          SLURM_ARRAY_TASK_ID=str(index), SLURM_CPUS_PER_TASK="40")
        stage.execute("fit", "100")

    def test_one_preparation_ten_distinct_full_fits_one_report(self):
        self.prepare()
        for i in range(10): self.fit(i)
        os.environ.update(SLURM_JOB_ID="300", SLURM_CPUS_PER_TASK="2")
        stage.execute("report", "100")
        fits = [a for _, a in self.calls if a[0] == "fit"]
        self.assertEqual(len(fits), 10)
        self.assertEqual({a[a.index("--constituent") + 1] for a in fits}, set(stage.CORE))
        self.assertTrue(all(a[a.index("--workers") + 1] == "40" for a in fits))
        self.assertEqual(sum(a[0] == "prepare" for _, a in self.calls), 1)
        self.assertEqual(sum(a[0] == "report" for _, a in self.calls), 1)
        self.assertFalse(stage.load(self.run / "parallel_execution.json")["llm_trained"])
        self.assertFalse(list((self.root / "results").glob("*latest*")))

    def test_login_execution_rejected(self):
        os.environ["SLURMD_NODENAME"] = "login-1"
        with self.assertRaisesRegex(RuntimeError, "compute allocation"): self.prepare()

    def test_missing_allocation_rejected(self):
        os.environ["SLURM_JOB_ID"] = ""
        with self.assertRaises(RuntimeError): self.prepare()

    def test_multiple_nodes_per_task_rejected(self):
        os.environ["SLURM_JOB_NUM_NODES"] = "10"
        with self.assertRaisesRegex(RuntimeError, "One node"): self.prepare()

    def test_invalid_parent_rejected(self):
        with self.assertRaises(RuntimeError): stage.context("fit", "../../bad")

    def test_duplicate_prepare_never_overwrites(self):
        self.prepare()
        original = (self.run / "preparation_complete.json").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "already exists"): self.prepare()
        self.assertEqual(original, (self.run / "preparation_complete.json").read_bytes())

    def test_invalid_array_id_rejected(self):
        self.prepare()
        with self.assertRaisesRegex(RuntimeError, "Invalid constituent task"): self.fit(10)
        self.assertFalse(any(a[0] == "fit" for _, a in self.calls))

    def test_duplicate_fit_preserved(self):
        self.prepare(); self.fit(0)
        with self.assertRaisesRegex(RuntimeError, "Model output already exists"): self.fit(0)

    def test_tampered_feature_manifest_stops_fitting(self):
        self.prepare()
        (self.run / "features/summary.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "Prepared input changed"): self.fit(0)

    def test_incomplete_models_prevent_report(self):
        self.prepare(); self.fit(0)
        with self.assertRaises(FileNotFoundError): stage.execute("report", "100")
        self.assertFalse((self.run / "report").exists())

    def test_failure_has_no_completion_record(self):
        self.prepare()
        with patch.object(stage, "call", side_effect=subprocess.CalledProcessError(1, "fit")):
            with self.assertRaises(subprocess.CalledProcessError): self.fit(0)
        self.assertFalse((self.run / "allocation_TEMP.json").exists())

    def test_real_checksum_verifier_rejects_changed_source(self):
        folder = self.root / "check"; (folder / "code").mkdir(parents=True)
        for name in stage.SOURCES: (folder / "code" / name).write_text("altered")
        # Use an independently loaded unmocked function.
        raw = {}; exec(compile(STAGE.read_text(), str(STAGE), "exec"), raw)
        with self.assertRaisesRegex(RuntimeError, "Code changed"): raw["verify_code"](folder)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        for name in ("logs", "results", "bin", ".venv-ml-cpu-py39/bin"):
            (self.root / name).mkdir(parents=True)
        py = self.root / ".venv-ml-cpu-py39/bin/python"
        py.write_text("#!/bin/sh\necho 'Python must not run on submit host' >&2\nexit 99\n")
        py.chmod(0o755)
        mock = '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
root=Path(os.environ["MOCK_ROOT"]); cmd=Path(sys.argv[0]).name
if cmd=="squeue": print(os.environ.get("MOCK_QUEUE", "")); sys.exit(0)
if cmd=="sbatch":
    files=list(root.glob("submit_*.json")); n=len(files)+1
    (root/("submit_%d.json"%n)).write_text(json.dumps({"args":sys.argv[1:],"body":sys.stdin.read()}))
    if os.environ.get("MOCK_FAIL")==str(n): sys.exit(1)
    print(str(1000+n)+";cluster"); sys.exit(0)
with (root/(cmd+".txt")).open("a") as f: f.write(" ".join(sys.argv[1:])+"\\n")
'''
        for cmd in ("squeue", "sbatch", "scancel", "scontrol"):
            p = self.root / "bin" / cmd; p.write_text(mock); p.chmod(0o755)
        self.env = {**os.environ, "PATH": str(self.root / "bin") + ":" + os.environ["PATH"],
                    "MOCK_ROOT": str(self.root), "HC_PROJECT_ROOT": str(self.root), "USER": "fixture"}

    def tearDown(self): self.tmp.cleanup()

    def invoke(self):
        return subprocess.run(["bash", str(SHELL)], env=self.env, text=True, capture_output=True)

    def test_400_cpu_chain_and_twenty_day_limit(self):
        r = self.invoke(); self.assertEqual(r.returncode, 0, r.stderr)
        submissions = [json.loads((self.root / ("submit_%d.json" % n)).read_text()) for n in (1,2,3)]
        prep, fit, report = [r["args"] for r in submissions]
        self.assertIn("--hold", prep)
        self.assertIn("--array=0-9%10", fit)
        self.assertIn("--cpus-per-task=40", fit)
        self.assertIn("--mem=128G", fit)
        self.assertIn("--time=20-00:00:00", fit)
        self.assertIn("--dependency=afterok:1001", fit)
        self.assertIn("--dependency=afterok:1002", report)
        self.assertNotIn("--dependency=singleton", fit)
        self.assertEqual((self.root / "scontrol.txt").read_text().strip(), "release 1001")
        self.assertFalse((self.root / "scancel.txt").exists())
        self.assertTrue((self.root / "results/a1_parallel_1001_jobs.tsv").is_file())
        for s in submissions:
            b = subprocess.run(["bash", "-n"], input=s["body"], text=True, capture_output=True)
            self.assertEqual(b.returncode, 0, b.stderr)

    def test_existing_campaign_never_cancelled(self):
        self.env["MOCK_QUEUE"] = "hc_train_a1"
        r = self.invoke(); self.assertNotEqual(r.returncode, 0)
        self.assertFalse(list(self.root.glob("submit_*.json")))
        self.assertFalse((self.root / "scancel.txt").exists())

    def test_training_submission_failure_rolls_back_only_new_held_prep(self):
        self.env["MOCK_FAIL"] = "2"
        r = self.invoke(); self.assertNotEqual(r.returncode, 0)
        self.assertEqual((self.root / "scancel.txt").read_text().strip(), "1001")
        self.assertFalse((self.root / "scontrol.txt").exists())

    def test_report_submission_failure_rolls_back_new_chain(self):
        self.env["MOCK_FAIL"] = "3"
        r = self.invoke(); self.assertNotEqual(r.returncode, 0)
        self.assertEqual((self.root / "scancel.txt").read_text().strip(), "1001 1002")

    def test_first_submission_rejection_does_not_cancel_anything(self):
        self.env["MOCK_FAIL"] = "1"
        r = self.invoke(); self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.root / "scancel.txt").exists())

    def test_unrelated_jobs_do_not_block(self):
        self.env["MOCK_QUEUE"] = "scms_bda\npcs_example"
        r = self.invoke(); self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__": unittest.main()
