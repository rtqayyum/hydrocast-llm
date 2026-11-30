import ast
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/submit_gpt2_water.sh'
class LauncherTests(unittest.TestCase):
    def run_launcher(self, fail=0, active=''):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);home=root/'home';proj=home/'hpc/hydrocast-llm';bins=root/'bin';bins.mkdir()
            for d in ('logs','results/reference_training_a1_parallel_3129345/report','.venv-hydrocast-dev-py39/bin'):
                (proj/d).mkdir(parents=True,exist_ok=True)
            (proj/'results/reference_training_a1_parallel_3129345/report/summary.json').write_text('{}')
            p=proj/'.venv-hydrocast-dev-py39/bin/python';p.write_text('#!/bin/sh\nexit 0\n');p.chmod(0o700)
            scripts={
                'squeue': '#!/bin/sh\nprintf "%s\\n" "$MOCK_ACTIVE"\n',
                'sbatch': '''#!/bin/bash
n=0
[[ ! -f "$STATE/count" ]] || n=$(cat "$STATE/count")
n=$((n+1)); echo "$n" > "$STATE/count"
printf '%s\\n' "$*" >> "$STATE/args"
cat > "$STATE/body$n"
if [[ "$n" == "$FAIL" ]]; then exit 1; fi
echo "$((9000+n))"
''',
                'scontrol': '#!/bin/sh\nprintf "%s\\n" "$*" >> "$STATE/release"\n',
                'scancel': '#!/bin/sh\nprintf "%s\\n" "$*" >> "$STATE/cancel"\n'}
            for n,s in scripts.items():
                p=bins/n;p.write_text(s);p.chmod(0o700)
            env=dict(os.environ,HOME=str(home),PATH=str(bins)+':'+os.environ['PATH'],STATE=str(root),FAIL=str(fail),MOCK_ACTIVE=active)
            result=subprocess.run(['bash',str(SCRIPT)],env=env,capture_output=True,text=True)
            outputs={p.name:p.read_text() for p in root.iterdir() if p.is_file()}
            return result,outputs
    def test_chain(self):
        r,o=self.run_launcher();self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn('--array=0-2%3',o['args']);self.assertIn('--array=0-29%10',o['args'])
        self.assertIn('--dependency=afterok:9001',o['args']);self.assertIn('--dependency=afterok:9002',o['args']);self.assertIn('--dependency=afterok:9003',o['args'])
        self.assertIn('--cpus-per-task=40',o['args']);self.assertIn('--time=20-00:00:00',o['args'])
        self.assertEqual(o['release'].strip(),'release 9001');self.assertNotIn('cancel',o)
        for i in range(1,5):
            self.assertEqual(subprocess.run(['bash','-n'],input=o['body%d'%i],text=True,capture_output=True).returncode,0)
        code=o['body1'].split("<<'PYTHON'\n",1)[1].split('\nPYTHON\n',1)[0]
        ast.parse(code,feature_version=(3,9))
    def test_submission_failure_preserves_other_jobs(self):
        r,o=self.run_launcher(fail=3);self.assertNotEqual(r.returncode,0)
        self.assertEqual(o['cancel'].strip(),'9001 9002');self.assertNotIn('release',o)
    def test_active_stops(self):
        r,o=self.run_launcher(active='hc_gpt2_global');self.assertNotEqual(r.returncode,0)
        self.assertNotIn('args',o);self.assertNotIn('cancel',o)
if __name__=='__main__':unittest.main()
