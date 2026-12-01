import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import gpu1 as g


def make_model():
    torch.manual_seed(11)
    return Tiny()


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Linear(24, 8)
        self.output = nn.Linear(8, 1)
    def forward(self, x):
        return self.output(torch.tanh(self.attention(x.flatten(-2)))).squeeze(-1)
    def stage(self, regional=False):
        for p in self.parameters(): p.requires_grad_(True)
        if regional:
            for p in self.attention.parameters(): p.requires_grad_(False)
        return dict(total_parameters=sum(p.numel() for p in self.parameters()),
                    frozen_names=[n for n,p in self.named_parameters() if not p.requires_grad])


PRED=np.dtype([('constituent','u1'),('panel','<i4'),('tile','<i4'),('station','<i4'),
               ('target_week','<i4'),('y','<f8'),('prediction','<f8'),('persistence','<f8')])


class Data:
    def __init__(self):
        self.meta={'training_cells':33,'validation_cells':33}
        self.regional=['region|TEMP']
        self.info={0:dict(constituent='TEMP',panel=0,panel_id='region|TEMP')}
        self.tiles={0:dict(stations=np.arange(3),scale=1.0,minimum=0.0)}
        self.batches=[(0,np.arange(12,20)),(0,np.arange(20,23))]
    def schedule(self,role,panel=None): return self.batches,33
    def batch(self,key,role):
        t,w=key
        raw=np.ones((len(w),3,12))
        x=np.stack([raw,raw],axis=-1).astype(np.float32)
        y=np.ones((len(w),3),np.float32)*0.6
        return x,y,np.ones_like(y,dtype=bool),raw,y.astype(np.float64),w


def fakebase():
    def table(path,values): Path(path).write_text(json.dumps(values))
    return SimpleNamespace(WaterUTP=Tiny,MODEL_ID='toy',SEEDS=g.SEEDS,CORE=['TEMP'],PRED=PRED,
        POLICY=dict(maximum_epochs=2,patience=100,learning_rate=1e-4),
        sorted_predictions=lambda a:a[np.lexsort((a['target_week'],a['station'],a['constituent']))],
        metric_rows=lambda a,m,s:[dict(mode=m,seed=s,samples=len(a))],table=table)


def fixture(root):
    g.dump(root/'dataset.json',dict(training_cells=33,validation_cells=33))
    g.dump(root/'policy.json',dict(model='toy'))
    g.dump(root/'panels.json',['region|TEMP'])
    identity=dict(dataset_sha256=g.sha(root/'dataset.json'),policy_sha256=g.sha(root/'policy.json'),
                  seed=42,mode='global',panel=None,model_id='toy')
    m=make_model();opt=torch.optim.Adam(m.parameters(),lr=1e-4)
    folder=root/'global_seed42';folder.mkdir()
    initial=dict(identity=identity,model=m.state_dict())
    g.save_checkpoint(folder/'initial.pt',initial)
    g.save_checkpoint(folder/'best.pt',dict(**initial,epoch=1,validation_mse=100.0))
    g.save_checkpoint(folder/'last.pt',dict(**initial,optimizer=opt.state_dict(),next_epoch=1,best=100.0,bad=0,torch_rng=torch.get_rng_state()))
    return folder,identity


class GPU1Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.device=torch.device('cpu');g.STOP=False
    def tearDown(self): self.tmp.cleanup()
    def test_physical_copy_does_not_share_inode(self):
        a=self.root/'a';a.write_bytes(b'data');b=self.root/'b'
        g.verified_copy(a,b);self.assertFalse(os.path.samefile(a,b))
        a.write_bytes(b'changed');self.assertEqual(b.read_bytes(),b'data')
    def test_copy_refuses_existing(self):
        a=self.root/'a';a.write_bytes(b'a')
        with self.assertRaises(RuntimeError):g.verified_copy(a,a)
    def test_bad_hash_refused(self):
        a=self.root/'a';a.write_bytes(b'abc')
        with self.assertRaises(RuntimeError):g.verified_copy(a,self.root/'b','0'*64)
    def test_checkpoint_roundtrip_optimizer(self):
        f,_=fixture(self.root);s=g.checked_checkpoint(f/'last.pt')
        self.assertEqual(s['next_epoch'],1);self.assertIn('param_groups',s['optimizer'])
    def test_corrupt_checkpoint_refused(self):
        f,_=fixture(self.root);(f/'last.pt').write_bytes(b'bad')
        with self.assertRaises(RuntimeError):g.checked_checkpoint(f/'last.pt')
    def test_stable_snapshot_and_identity(self):
        f,i=fixture(self.root)
        dest=self.root/'snapshot'
        r=g.stable_seed(self.root,dest,42,i['dataset_sha256'],i['policy_sha256'],'toy')
        self.assertEqual(r['completed_epoch'],1)
        self.assertFalse(os.path.samefile(f/'last.pt',dest/'last.pt'))
    def test_inconsistent_best_last_refused(self):
        f,i=fixture(self.root);s=g.checked_checkpoint(f/'best.pt');s['validation_mse']=10
        g.save_checkpoint(f/'best.pt',s)
        with self.assertRaises(RuntimeError):
            g.stable_seed(self.root,self.root/'snap',42,i['dataset_sha256'],i['policy_sha256'],'toy')
    def test_masked_accumulation_equals_full_batch(self):
        rng=np.random.default_rng(41)
        x=rng.normal(size=(7,3,12,2)).astype(np.float32)
        y=rng.normal(size=(7,3)).astype(np.float32)
        mask=rng.random((7,3))>0.45
        # A microbatch with no labels must contribute zero, not a different denominator.
        mask[:2]=False
        a=make_model();b=copy.deepcopy(a)
        oa=torch.optim.Adam(a.parameters(),lr=1e-4);ob=torch.optim.Adam(b.parameters(),lr=1e-4)
        fa=g.step(a,oa,x,y,mask,self.device,7)
        fb=g.step(b,ob,x,y,mask,self.device,2)
        self.assertEqual(fa[1],fb[1]);self.assertAlmostEqual(fa[0],fb[0],places=5)
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,rtol=1e-5,atol=1e-7)
    def test_empty_batch_refused(self):
        d=Data();x,y,m,*_=d.batch(d.batches[0],1);m[:]=False
        a=make_model();o=torch.optim.Adam(a.parameters())
        with self.assertRaises(RuntimeError):g.step(a,o,x,y,m,self.device,4)
    def test_real_global_and_regional_loops(self):
        folder,_=fixture(self.root);base=fakebase();data=Data()
        g.fit(base,data,self.root,42,'global',self.device)
        summary=g.load(folder/'summary.json')
        self.assertEqual(summary['training_cells_per_epoch'],33)
        self.assertEqual(g.checked_checkpoint(folder/'last.pt')['next_epoch'],2)
        old=g.sha(folder/'best.pt')
        for mode in ['S1','S3']:g.fit(base,data,self.root,42,mode,self.device,'region|TEMP')
        self.assertEqual(g.sha(folder/'best.pt'),old)
        g.verify_archive(self.root,42)
        self.assertEqual(g.load(self.root/'regional/seed42_panel0000_S1/summary.json')['validation_cells'],33)
    def test_archive_rejects_changed_parent(self):
        folder,_=fixture(self.root);g.archive_global(self.root,42)
        self.assertEqual((self.root/'global_before_regional/seed42/best.pt').stat().st_mode&0o222,0)
        s=g.checked_checkpoint(folder/'best.pt');s['epoch']=2;g.save_checkpoint(folder/'best.pt',s)
        with self.assertRaises(RuntimeError):g.verify_archive(self.root,42)
    def test_signal_checkpoint_restarts_remaining_batch(self):
        folder,_=fixture(self.root);base=fakebase();data=Data()
        g.STOP=True
        with self.assertRaises(SystemExit) as e:g.fit(base,data,self.root,42,'global',self.device)
        self.assertEqual(e.exception.code,75)
        partial=g.checked_checkpoint(folder/'resume.pt')
        self.assertEqual(partial['next_epoch'],1);self.assertEqual(partial['next_batch'],1)
        self.assertEqual(partial['seen'],24)
        g.STOP=False;g.fit(base,data,self.root,42,'global',self.device)
        self.assertEqual(g.checked_checkpoint(folder/'last.pt')['next_epoch'],2)
        self.assertEqual(g.load(folder/'summary.json')['training_cells_per_epoch'],33)
    def test_runtime_does_not_control_slurm_jobs(self):
        source=Path(g.__file__).read_text()
        self.assertNotIn('scancel',source);self.assertNotIn('scontrol',source)
    def test_production_requires_cuda(self):
        source=Path(g.__file__).read_text()
        self.assertIn('refusing CPU fallback',source)
        self.assertIn('torch.cuda.device_count()==1',source)
    @unittest.skipUnless(torch.cuda.is_available(),'No CUDA device in this test environment')
    def test_actual_cuda_step(self):
        d=Data();x,y,mask,*_=d.batch(d.batches[0],1)
        m=make_model().cuda();o=torch.optim.Adam(m.parameters(),lr=1e-4)
        value,count=g.step(m,o,x,y,mask,torch.device('cuda:0'),4)
        self.assertEqual(count,24);self.assertTrue(np.isfinite(value))


if __name__=='__main__':unittest.main()
