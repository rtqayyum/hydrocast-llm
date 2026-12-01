import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class LauncherTests(unittest.TestCase):
    def test_submission_has_one_gpu_and_no_cpu_job_cancellation(self):
        script=Path(__file__).resolve().parents[1]/'scripts/submit_gpu1.sh'
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);home=root/'home';p=home/'hpc/hydrocast-llm/.venv-hydrocast-dev-py39/bin'
            p.mkdir(parents=True);(p/'python').write_text('#!/bin/sh\nexit 0\n');(p/'python').chmod(0o755)
            code=root/'code';code.mkdir();shutil.copyfile(script,code/'submit_gpu1.sh');(code/'gpu1.py').write_text('# test\n')
            bin=root/'bin';bin.mkdir();log=root/'calls';count=root/'count';count.write_text('100')
            commands={
                'squeue':'exit 0',
                'scontrol':'if [ "$1" = show ]; then echo "PartitionName=gpuq MaxTime=7-00:00:00"; fi',
                'scancel':'echo "UNEXPECTED CANCEL $*" >> "$CALLS"; exit 1',
                'sbatch':'cat >/dev/null; echo "$*" >> "$CALLS"; N=$(cat "$COUNT"); N=$((N+1)); echo "$N" > "$COUNT"; echo "$N"',
            }
            for name,body in commands.items():
                f=bin/name;f.write_text('#!/bin/bash\n'+body+'\n');f.chmod(0o755)
            env=dict(os.environ,HOME=str(home),PATH=str(bin)+':'+os.environ['PATH'],CALLS=str(log),COUNT=str(count),USER='test')
            r=subprocess.run(['bash',str(code/'submit_gpu1.sh')],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            calls=log.read_text().splitlines();self.assertEqual(len(calls),4)
            self.assertNotIn('--gres=',calls[0])
            self.assertIn('--gres=gpu:1',calls[1]);self.assertIn('--array=0-2%1',calls[1])
            self.assertIn('--gres=gpu:1',calls[2]);self.assertIn('--array=0-29%1',calls[2])
            self.assertIn('--dependency=afterok:102',calls[2]);self.assertIn('--time=7-00:00:00',calls[1])
            self.assertIn('--cpus-per-task=64',calls[1]);self.assertNotIn('UNEXPECTED',log.read_text())
            self.assertIn('CPU training jobs were NOT cancelled',r.stdout)
    def test_shell_syntax(self):
        folder=Path(__file__).resolve().parents[1]/'scripts'
        for name in ('submit_gpu1.sh','monitor_gpu1.sh'):
            subprocess.run(['bash','-n',str(folder/name)],check=True)


if __name__=='__main__':unittest.main()
