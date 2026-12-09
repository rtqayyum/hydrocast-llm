"""Lightweight synthetic contract tests; synthetic scores are NOT research results."""
from pathlib import Path
import csv
import json
import tempfile
import os
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from neural_baselines import CORE, MODELS, SEEDS, CFG, SCHEMA, sha, model_make, dataset_load, fit, sample_key_digest
from paper_tables import CLASSICAL_NAMES, classical_read, aggregate, render_one

class Contracts(unittest.TestCase):
    def test_architectures_forward_and_gradients(self):
        torch.set_num_threads(2)
        for name in MODELS:
            obj=model_make(name)
            x=torch.randn(7,26); y=obj(x)
            self.assertEqual(tuple(y.shape),(7,))
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in obj.parameters()))

    def make_data(self, home, n=130, v=45):
        root=Path(home)/'features';folder=root/'TEMP';folder.mkdir(parents=True)
        def pack(m,role,week):
            rng=np.random.default_rng(42+role)
            z=np.zeros(m,dtype=SCHEMA)
            z['station']=np.arange(m)%5;z['panel']=np.arange(m)%2;z['target_week']=week
            z['role']=role;z['y']=rng.normal(5,1,m);z['minimum']=0;z['scale']=10
            z['persistence']=z['y']+0.3;z['station_median']=5.2
            x=rng.normal(0,0.5,(m,26)).astype('f4');x[:,12:24]=1
            x[:,24]=1;x[:,25]=2/28
            return x,z
        xtr,tr=pack(n,1,1700);xva,va=pack(v,2,1950)
        for nm,arr in (('train_x.npy',xtr),('validation_x.npy',xva),('train_records.npy',tr),('validation_records.npy',va)):
            np.save(folder/nm,arr)
        doc={'status':'prepared','training_rows':n,'validation_rows':v,
           'output_hashes':{p.name:sha(p) for p in folder.glob('*.npy')}}
        (folder/'summary.json').write_text(json.dumps(doc))
        main={'status':'baseline_features_complete','query_targets_materialized':False,
              'output_hashes':{'TEMP/summary.json':sha(folder/'summary.json')}}
        (root/'summary.json').write_text(json.dumps(main))
        return root

    def test_full_data_and_resume_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root=self.make_data(td)
            arrays, spec, sourcehash=dataset_load(root,'TEMP')
            self.assertEqual(len(arrays['train_x.npy']),130)
            self.assertEqual(len(arrays['validation_x.npy']),45)
            self.assertEqual(len(sample_key_digest(arrays['train_records.npy'])),64)
            out=Path(td)/'fit'
            a=SimpleNamespace(features=str(root),out=str(out),constituent='TEMP',model='DLinearStyle',seed=42,cpus=1,resume=False)
            old=dict(CFG)
            try:
                CFG['maximum_epochs']=3;CFG['patience']=2;CFG['batch_size']=64
                fit(a)
            finally:
                CFG.clear();CFG.update(old)
            summary=json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['training_rows'],130)
            self.assertEqual(summary['validation_rows'],45)
            self.assertTrue(summary['checkpoint_replay_verified'])
            self.assertTrue((out/'initial.pt').is_file())
            self.assertTrue((out/'best.pt').is_file())
            with (out/'validation_metrics.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(int(rows[0]['samples']),45)

    def test_paper_tables_no_fabricated_neural_rows(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'classical.csv'
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['constituent','model','data_split','samples','mae','rmse','mse','mse_skill','wmape_pct'])
                w.writeheader()
                for c in CORE:
                    for i,model in enumerate(CLASSICAL_NAMES):
                        w.writerow({'constituent':c,'model':model,'data_split':'A1_validation_2015_2019',
                                    'samples':100,'mae':i+0.1,'rmse':i+0.5,'mse':i+0.25,
                                    'mse_skill':1/(i+2), 'wmape_pct': '' if c in ('TEMP','pH') else i+10})
            rows=aggregate(classical_read(path),[])
            self.assertEqual(len(rows),90)
            render_one(rows,CORE[:5],Path(td)/'paper')
            html=(Path(td)/'paper.html').read_text()
            tex=(Path(td)/'paper.tex').read_text()
            self.assertIn('MAE',html);self.assertIn('\\begin{sidewaystable}',tex)
            self.assertNotIn('Neural: ',html)

if __name__=='__main__':unittest.main()