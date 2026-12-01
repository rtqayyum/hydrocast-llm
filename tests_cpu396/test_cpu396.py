import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import cpu396 as C


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
    def forward(self, x):
        return self.layer(x).squeeze(-1)
    def stage(self, regional=False):
        return {"total_parameters": 3, "trainable_parameters": 3, "frozen_names": []}


class Data:
    def __init__(self):
        rng = np.random.default_rng(5)
        self.x = rng.normal(size=(29, 3, 2)).astype(np.float32)
        self.y = rng.normal(size=(29, 3)).astype(np.float32)
        mask = rng.random((3, 29)) > 0.5
        mask[0, :] = True
        roles = mask.astype(np.uint8)
        roles[:, 21:] *= 2
        self.tiles = {0: {"roles": roles}}
        self.meta = {"training_cells": int((roles == 1).sum()), "validation_cells": int((roles == 2).sum())}
    def schedule(self, role, panel=None):
        origins = np.flatnonzero((self.tiles[0]["roles"] == int(role)).any(0))
        if role == 1:
            chunks = [origins[:1], origins[1:5], origins[5:]]
        else:
            chunks = [origins[:2], origins[2:5], origins[5:]]
        return [(0, c) for c in chunks if len(c)], int((self.tiles[0]["roles"] == int(role)).sum())
    def batch(self, key, role):
        _, offsets = key
        return self.x[offsets], self.y[offsets], (self.tiles[0]["roles"][:, offsets] == role).T, None, None, offsets


class Base:
    WaterUTP = Toy
    POLICY = {"learning_rate": 1e-4, "maximum_epochs": 3, "patience": 100}
    PRED = np.dtype([("constituent", "i4"), ("station", "i4"), ("target_week", "i4"),
                     ("panel", "i4"), ("y", "f8"), ("prediction", "f8"), ("persistence", "f8")])
    dump = staticmethod(C.dump)
    @staticmethod
    def masked_mse(pred, y, mask):
        return (pred[mask] - y[mask]).square().mean()
    @staticmethod
    def checkpoint(path):
        if C.sha(path) != C.load(Path(path).with_suffix('.sha256.json'))['sha256']:
            raise RuntimeError('Hash mismatch')
        return torch.load(path, weights_only=True, map_location='cpu')
    @staticmethod
    def atomic_checkpoint(path, state):
        path = Path(path)
        torch.save(state, path)
        C.dump(path.with_suffix('.sha256.json'), {'sha256': C.sha(path)})
    @staticmethod
    def sorted_predictions(a):
        return a[np.lexsort((a['target_week'], a['station'], a['constituent']))]
    @staticmethod
    def metric_rows(a, mode, seed):
        return [{"mode": mode, "seed": seed, "samples": len(a)}]
    @staticmethod
    def table(path, rows):
        Path(path).write_text(json.dumps(rows))
    @staticmethod
    def evaluate(model, data, batches, save_predictions=False):
        model.eval()
        pieces, sse, n = [], 0., 0
        with torch.no_grad():
            for key in batches:
                x,y,m,*_ = data.batch(key,2)
                pred=model(torch.from_numpy(x)).numpy()
                sse += float(((pred[m]-y[m])**2).sum()); n+=int(m.sum())
                b,st=np.where(m)
                a=np.zeros(len(b),dtype=Base.PRED)
                a['station']=st; a['target_week']=key[1][b]
                a['y']=y[m]; a['prediction']=pred[m]
                pieces.append(a)
        return sse/n,n,np.concatenate(pieces)


def worker(rank, world, init, folder):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=init,rank=rank,world_size=world)
    try:
        data=Data()
        torch.manual_seed(44)
        model=Toy()
        initial=copy.deepcopy(model.state_dict())
        ddp=DDP(model,broadcast_buffers=False)
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        reference=Toy(); reference.load_state_dict(initial)
        reference_opt=torch.optim.SGD(reference.parameters(),lr=.01)
        counts=0
        for key in data.schedule(1)[0]:
            _,local,total=C.ddp_step(Base,data,ddp,opt,key)
            counts+=local
            C.serial_step(Base,data,reference,reference_opt,key)
            for a,b in zip(model.parameters(),reference.parameters()):
                assert torch.allclose(a,b,atol=1e-7,rtol=1e-6),(a,b)
        n=torch.tensor(counts); dist.all_reduce(n)
        assert int(n)==data.meta['training_cells']
        del ddp
        C.train_global(Base,data,Path(folder),42)
        if rank==0:
            out=Path(folder)/'global_seed42'
            last=Base.checkpoint(out/'last.pt')
            assert last['next_epoch']==3 and len(last['rank_rng'])==world
            summary=C.load(out/'summary.json')
            assert summary['training_cells_per_epoch']==data.meta['training_cells']
            assert summary['validation_cells']==data.meta['validation_cells']
            C.verify_archive(Path(folder),42)
            assert not (Path(folder)/'global_before_regional/seed42/best.pt').stat().st_mode & 0o222
        dist.barrier()
        # Resume the finished synthetic run, including retained distributed RNG states.
        C.train_global(Base,data,Path(folder),42)
    finally:
        dist.destroy_process_group()


def initialize(root, seed=42, best_epoch=1):
    C.dump(root/'dataset.json',{'toy':True})
    C.dump(root/'policy.json',{'model':'toy'})
    identity={'dataset_sha256':C.sha(root/'dataset.json'),'policy_sha256':C.sha(root/'policy.json'),
              'seed':seed,'mode':'global','panel':None,'model_id':'toy'}
    out=root/('global_seed%d'%seed); out.mkdir()
    torch.manual_seed(seed); model=Toy(); opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    x=torch.ones(2,3,2); loss=model(x).square().mean(); loss.backward(); opt.step()
    Base.atomic_checkpoint(out/'initial.pt',{'identity':identity,'model':model.state_dict()})
    Base.atomic_checkpoint(out/'best.pt',{'identity':identity,'model':model.state_dict(),'epoch':best_epoch,'validation_mse':100.})
    Base.atomic_checkpoint(out/'last.pt',{'identity':identity,'model':model.state_dict(),'optimizer':opt.state_dict(),
        'next_epoch':1,'best':100.,'bad':0,'torch_rng':torch.get_rng_state()})
    (out/'epochs.jsonl').write_text('{"epoch":1}\n{"epoch":2}\n{"epoch":')


class Checks(unittest.TestCase):
    def test_masked_gradient_and_training_three_ranks(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); initialize(root)
            mp.spawn(worker,args=(3,'file://'+str(root/'rendezvous'),str(root)),nprocs=3,join=True)
    def test_snapshot_preserves_source_and_filters_logs(self):
        with tempfile.TemporaryDirectory() as td:
            old=Path(td)/'old'; new=Path(td)/'new'; old.mkdir(); new.mkdir(); initialize(old)
            for f in ('dataset.json','policy.json'):
                (new/f).write_bytes((old/f).read_bytes())
            before=C.sha(old/'global_seed42/last.pt')
            result=C.snapshot_seed(old,new,42)
            self.assertEqual(result['completed_epoch'],1)
            self.assertEqual(before,C.sha(old/'global_seed42/last.pt'))
            self.assertEqual((new/'global_seed42/epochs.jsonl').read_text(),'{"epoch": 1}\n')
    def test_incoherent_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as td:
            old=Path(td)/'old'; new=Path(td)/'new'; old.mkdir(); new.mkdir(); initialize(old,best_epoch=2)
            for f in ('dataset.json','policy.json'):(new/f).write_bytes((old/f).read_bytes())
            with self.assertRaisesRegex(RuntimeError,'consistent'):
                C.snapshot_seed(old,new,42)
            self.assertFalse((new/'global_seed42/last.pt').exists())
    def test_corrupt_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); initialize(root)
            (root/'global_seed42/last.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'being written'):
                C.copy_checked_checkpoint(root/'global_seed42/last.pt',root/'copy.pt')
    def test_no_speedup_cannot_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); C.dump(root/'benchmark.json',{'switch_recommended':False})
            with patch('cpu396.subprocess.run') as run:
                with self.assertRaises(RuntimeError):C.refresh_and_switch(root)
                run.assert_not_called()
    def test_wrong_job_name_refused(self):
        result=type('R',(),{'stdout':'3129358_0|another_project|RUNNING\n'})()
        with patch('cpu396.subprocess.run',return_value=result):
            with self.assertRaisesRegex(RuntimeError,'mismatched'):C.scheduler_jobs()
    def test_running_regional_refused(self):
        result=type('R',(),{'stdout':'3129359_0|hc_gpt2_regional|RUNNING\n'})()
        with patch('cpu396.subprocess.run',return_value=result):
            with self.assertRaisesRegex(RuntimeError,'already started'):C.scheduler_jobs()
    def test_other_jobs_not_selected(self):
        result=type('R',(),{'stdout':'123456|other_project|RUNNING\n3129358_0|hc_gpt2_global|RUNNING\n'})()
        with patch('cpu396.subprocess.run',return_value=result):
            self.assertEqual([x[0] for x in C.scheduler_jobs()],['3129358'])
    def test_runtime_guard(self):
        with patch.dict(os.environ,{'SLURM_JOB_ID':'','SLURMD_NODENAME':''}),patch('sys.argv',['cpu396.py','global','--run','/tmp/no']):
            with self.assertRaisesRegex(RuntimeError,'Compute'):C.main()


class LauncherChecks(unittest.TestCase):
    def execute(self, failure=0, active='', release_failure=False):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        home=Path(t.name); root=home/'hpc/hydrocast-llm'
        (root/'logs').mkdir(parents=True); (root/'results/reference_gpt2_water_3129357').mkdir(parents=True)
        (root/'results/reference_gpt2_water_3129357/preparation_complete.json').write_text('{}')
        py=root/'.venv-hydrocast-dev-py39/bin/python'; py.parent.mkdir(parents=True); py.symlink_to('/bin/true')
        tools=home/'bin'; tools.mkdir()
        scripts={
            'sbatch': '#!/bin/bash\nN=0; [ ! -f "$MOCK/count" ] || N=$(cat "$MOCK/count")\nN=$((N+1)); echo "$N" > "$MOCK/count"\nprintf "%s\\n" "$*" > "$MOCK/args_$N"\ncat > "$MOCK/batch_$N"\nif [ "$N" = "$FAIL_AT" ]; then exit 1; fi\necho $((7000+N))\n',
            'squeue': '#!/bin/bash\nprintf "%s\\n" "$ACTIVE"\n',
            'scancel': '#!/bin/bash\nprintf "%s\\n" "$*" >> "$MOCK/cancelled"\n',
            'scontrol': '#!/bin/bash\nprintf "%s\\n" "$*" >> "$MOCK/controls"\nexit "$RELEASE_FAIL"\n',
            'srun': '#!/bin/bash\nexit 0\n',
        }
        for name,text in scripts.items():
            f=tools/name; f.write_text(text)
            f.chmod(0o755)
        env=dict(os.environ,HOME=str(home),USER='test',MOCK=str(home),FAIL_AT=str(failure),ACTIVE=active,
                 RELEASE_FAIL='1' if release_failure else '0',PATH=str(tools)+':'+os.environ['PATH'])
        script=Path(os.environ.get('CPU396_LAUNCHER', str(Path(__file__).with_name('submit_cpu396.sh'))))
        result=subprocess.run(['bash',str(script)],env=env,capture_output=True,text=True)
        return home,result
    def test_submission_requests_396_and_400_cpus(self):
        home,result=self.execute()
        self.assertEqual(result.returncode,0,result.stderr+result.stdout)
        global_args=(home/'args_3').read_text()
        self.assertIn('--nodes=3',global_args); self.assertIn('--cpus-per-task=44',global_args)
        self.assertIn('--array=0-2%3',global_args); self.assertIn('--time=20-00:00:00',global_args)
        regional=(home/'args_4').read_text()
        self.assertIn('--cpus-per-task=40',regional); self.assertIn('--array=0-29%10',regional)
        self.assertFalse((home/'cancelled').exists())
        for n in range(1,6):
            subprocess.run(['bash','-n',str(home/('batch_%d'%n))],check=True)
    def test_partial_submission_only_cancels_new_jobs(self):
        home,result=self.execute(failure=3)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual((home/'cancelled').read_text().strip(),'7001 7002')
    def test_duplicate_submission_refused(self):
        home,result=self.execute(active='hc_cpu396_global')
        self.assertNotEqual(result.returncode,0)
        self.assertFalse((home/'count').exists())
    def test_release_failure_only_cancels_new_chain(self):
        home,result=self.execute(release_failure=True)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual((home/'cancelled').read_text().strip(),'7001 7002 7003 7004 7005')


if __name__=='__main__':
    unittest.main(verbosity=2)
