"""Synthetic tests only: no HPC production data or real GPT weights are bundled."""
import copy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

import utp_water_model as m
import utp_water_training as t

torch.set_num_threads(1)


def fixture(root):
    root = Path(root)
    run, baseline, contract, index = [root / n for n in ('run', 'baseline', 'contract', 'index')]
    for p in (run, baseline / 'report', baseline / 'features', contract / 'roles', index):
        p.mkdir(parents=True)
    nodes, source_nodes = [], []
    weekly, candidates, assignments = [], [], []
    # Two distinct panels; each has five stations and one spatial tile.
    for sid in range(10):
        panel = sid // 5
        row = {'station_index': sid, 'station_id': 's%d' % sid, 'region_id': 'pfaf4:%d' % (1000 + panel),
               'constituent': 'TEMP', 'partition': 0, 'weekly_start': len(weekly), 'candidate_start': len(candidates)}
        for week in range(1700, 1720):
            value = 2 + sid * 0.01 + (week - 1700) * 0.02
            weekly.append((sid, week, value, 1, t.ANCHOR + 7 * week - 1, t.ANCHOR + 7 * week + 6))
            if week >= 1712:
                role = 1 if week < 1718 else 2
                candidates.append((sid, week, t.ANCHOR + 7*(week-1), 10, 15))
                assignments.append((role, role == 1 and week >= 1716, panel))
        # Future value must not enter a train/validation representation.
        weekly.append((sid, 2500, 123456, 1, t.ANCHOR+17500, t.ANCHOR+17507))
        row['weekly_stop'], row['candidate_stop'] = len(weekly), len(candidates)
        source_nodes.append(row)
        nodes.append({**row, 'node_index_row': sid, 'tile': panel, 'node_position': sid % 5,
                      'scaler_id': 'pfaf4:%d|TEMP' % (1000+panel), 'training_median': 2.2})
    files = {}
    for name, data, dtype in [('weekly_observed.npy', weekly, t.WEEKLY), ('candidate_windows.npy', candidates, t.CANDIDATE)]:
        p = index / name; np.save(p, np.array(data, dtype=dtype))
        files[name] = {'path': str(p), 'rows': len(data), 'sha256': t.sha(p)}
    roles = contract / 'roles/000.npy'; np.save(roles, np.array(assignments, dtype=t.ASSIGNMENT))
    t.table(index/'node_index.csv', source_nodes)
    t.dump(index/'source_arrays.json', {'0': files})
    t.dump(index/'summary.json', {'output_hashes': {n:t.sha(index/n) for n in ('node_index.csv','source_arrays.json')}})
    t.table(contract/'model_nodes.csv', nodes)
    t.table(contract/'tiles.csv', [{'tile': i, 'nodes':5} for i in range(2)])
    t.table(contract/'station_exclusion_groups.csv', [{'station_index':i,'reserved':'False'} for i in range(10)])
    t.table(contract/'region_training_support.csv', [{'region_id':'pfaf4:%d'%(1000+i),'constituent':'TEMP','s1_selection_feasible':'True'} for i in range(2)])
    scalers = {'pfaf4:%d|TEMP'%(1000+i):{'minimum':1.0,'maximum':4.0,'scale':3.0} for i in range(2)}
    t.dump(contract/'transforms.json',scalers)
    c = {'amendment':'A1_MAINBASIN_FIXED_CALENDAR','explicit_fold4_reserved':True,
         'reserved_nodes_excluded_from_context':True,'panel_index':str(index),
         'calendar':{'validation_labels_available_by':t.ANCHOR+7*1800},
         'output_hashes':{n:t.sha(contract/n) for n in ('model_nodes.csv','tiles.csv','transforms.json','station_exclusion_groups.csv','region_training_support.csv','roles/000.npy')}}
    t.dump(contract/'summary.json',c)
    t.dump(baseline/'preparation_complete.json',{'contract':str(contract),'inputs':{str(contract/'summary.json'):t.sha(contract/'summary.json')}})
    t.dump(baseline/'report/summary.json',{'status':'full_training_baseline_campaign_complete','test_evaluation':False,'training_rows':60,'validation_rows':20})
    for code in t.CORE:
        d=baseline/'features'/code;d.mkdir()
        t.dump(d/'summary.json',{'training_rows':60 if code=='TEMP' else 0,'validation_rows':20 if code=='TEMP' else 0})
    return run,baseline,contract,index


class ModelTests(unittest.TestCase):
    def test_haar_constant_and_scaling(self):
        x=np.full((2,5,12),3.0)
        np.testing.assert_allclose(m.haar_trend(x), x,atol=1e-6)
        y=np.arange(120,dtype=float).reshape(2,5,12)
        np.testing.assert_allclose(m.haar_trend(y*3),m.haar_trend(y)*3,atol=1e-5)

    def test_haar_invalid(self):
        for x in (np.zeros(11),np.full(12,np.nan)):
            with self.assertRaises(ValueError):m.haar_trend(x)

    def test_shapes_and_batch_independence(self):
        torch.manual_seed(1)
        net=m.WaterUTP(width=24,heads=4,channels=2,dropout=0).eval()
        x=torch.randn(3,5,12,2)
        with torch.no_grad():
            allp=net(x); solo=net(x[:1])
        self.assertEqual(allp.shape,(3,5))
        torch.testing.assert_close(allp[:1],solo,atol=1e-5,rtol=1e-5)
        self.assertEqual(net(torch.randn(1,1,12,2)).shape,(1,1))

    def test_frozen_attention_exact_after_update(self):
        net=m.WaterUTP(width=24,heads=4,channels=2,dropout=0)
        s=net.stage(True);self.assertEqual(len(s['frozen_names']),8)
        before={n:p.detach().clone() for n,p in net.named_parameters()}
        opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=1e-4)
        x=torch.randn(2,5,12,2);y=torch.randn(2,5)
        m.masked_mse(net(x),y,torch.ones_like(y,dtype=torch.bool)).backward();opt.step()
        self.assertTrue(all(torch.equal(before[n],p) for n,p in net.named_parameters() if n in s['frozen_names']))
        self.assertTrue(any(not torch.equal(before[n],p) for n,p in net.named_parameters() if p.requires_grad))
        self.assertEqual(net.stage(False)['frozen_names'],[])

    def test_mask_nan_and_empty(self):
        pred=torch.tensor([[1.,2.]],requires_grad=True);truth=torch.tensor([[3.,float('nan')]])
        loss=m.masked_mse(pred,truth,torch.tensor([[True,False]]));self.assertEqual(loss.item(),4)
        loss.backward();self.assertEqual(pred.grad[0,1].item(),0)
        with self.assertRaises(ValueError):m.masked_mse(pred,truth,torch.zeros_like(pred,dtype=torch.bool))

    def test_gpt_attention_against_explicit_algebra(self):
        torch.manual_seed(5);block=m.GPTBlock(24,4,0).eval();x=torch.randn(2,5,24)
        with torch.no_grad():
            q,k,v=block.qkv(block.ln_1(x)).chunk(3,-1)
            q,k,v=[a.reshape(2,5,4,6).transpose(1,2) for a in (q,k,v)]
            scores=q@k.transpose(-1,-2)/math.sqrt(6)
            scores=scores.masked_fill(torch.triu(torch.ones(5,5,dtype=torch.bool),diagonal=1),float('-inf'))
            z=(scores.softmax(-1)@v).transpose(1,2).reshape(2,5,24)
            a=x+block.attention_out(z);u=block.mlp_in(block.ln_2(a))
            g=.5*u*(1+torch.tanh(math.sqrt(2/math.pi)*(u+.044715*u**3)))
            wanted=a+block.mlp_out(g)
            torch.testing.assert_close(block(x),wanted,rtol=1e-5,atol=1e-6)

    def test_hf_weight_orientation(self):
        block=m.GPTBlock(24,4,0)
        names={'ln_1':(24,), 'ln_2':(24,),'attn.c_attn':(24,72),'attn.c_proj':(24,24),'mlp.c_fc':(24,96),'mlp.c_proj':(96,24)}
        values={}
        for name,shape in names.items():
            values['h.0.'+name+'.weight']=torch.randn(shape)
            values['h.0.'+name+'.bias']=torch.randn(shape[-1])
        h=mock.Mock();h.get_tensor.side_effect=lambda k:values[k]
        block.load_hf(h,'h.0.')
        torch.testing.assert_close(block.qkv.weight,values['h.0.attn.c_attn.weight'].T)
        torch.testing.assert_close(block.mlp_out.weight,values['h.0.mlp.c_proj.weight'].T)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.run,self.baseline,self.contract,self.index=fixture(self.root)
    def tearDown(self):self.tmp.cleanup()

    def test_prepare_counts_and_no_query(self):
        d=t.prepare(self.run,self.baseline)
        self.assertEqual((d['training_cells'],d['validation_cells']),(60,20))
        self.assertEqual(len(d['tiles']),2)
        ds=t.Dataset(self.run)
        for z in ds.tiles.values():
            self.assertFalse((z['roles']==3).any());self.assertFalse(np.any(z['values']==123456))
        self.assertEqual(ds.schedule(1)[1],60);self.assertEqual(ds.schedule(2)[1],20)
        self.assertEqual(ds.schedule('adaptation')[1],20)

    def test_asof_hides_last_historical_bin(self):
        t.prepare(self.run,self.baseline);ds=t.Dataset(self.run)
        key=ds.schedule(1)[0][0];x,y,mask,raw,physical,weeks=ds.batch(key,1)
        self.assertTrue(np.isnan(raw[:,:,-1]).all())
        self.assertEqual(x.shape[-2:],(12,2));self.assertTrue(np.isfinite(x).all())
        self.assertEqual(int(mask.sum()),30)

    def test_target_perturbation_does_not_change_history(self):
        t.prepare(self.run,self.baseline);ds=t.Dataset(self.run)
        tile, offsets=ds.schedule(2)[0][0]
        key=(tile,offsets[:1]);x1=ds.batch(key,2)[0]
        ds.tiles[tile]['values'][:,offsets[0]:]+=1000
        x2=ds.batch(key,2)[0]
        np.testing.assert_array_equal(x1,x2)

    def test_fill_does_not_extend_carried_values(self):
        raw=np.full((1,1,12),np.nan);raw[0,0,0]=3
        out=t.fill(raw,np.array([9.]));np.testing.assert_array_equal(out[0,0,:5],[3,3,3,9,9])

    def test_protected_node_refused(self):
        p=self.contract/'station_exclusion_groups.csv';rs=t.rows(p);rs[0]['reserved']='True';t.table(p,rs)
        c=t.load(self.contract/'summary.json');c['output_hashes'][p.name]=t.sha(p);t.dump(self.contract/'summary.json',c)
        prep=t.load(self.baseline/'preparation_complete.json');prep['inputs'][str(self.contract/'summary.json')]=t.sha(self.contract/'summary.json');t.dump(self.baseline/'preparation_complete.json',prep)
        with self.assertRaisesRegex(RuntimeError,'Protected context'):t.prepare(self.run,self.baseline)

    def test_changed_array_refused(self):
        p=self.index/'weekly_observed.npy'
        with p.open('ab') as f:f.write(b'x')
        with self.assertRaisesRegex(RuntimeError,'Input changed'):t.prepare(self.run,self.baseline)

    def test_real_small_global_and_regional_fit(self):
        policy=dict(t.POLICY);policy.update(maximum_epochs=2,patience=1)
        constructor=lambda:m.WaterUTP(width=24,heads=4,channels=2,dropout=0)
        with mock.patch.object(t,'POLICY',policy),mock.patch.object(t,'WaterUTP',constructor),mock.patch.object(m.WaterUTP,'pretrained',lambda self,path:None):
            t.prepare(self.run,self.baseline);ds=t.Dataset(self.run)
            t.fit(self.run,ds,42,'global')
            globalstate=t.checkpoint(self.run/'global_seed42/best.pt')
            initial=t.checkpoint(self.run/'global_seed42/initial.pt')
            self.assertTrue(any(not torch.equal(initial['model'][k],globalstate['model'][k]) for k in initial['model']))
            panel=ds.regional[0]
            t.fit(self.run,ds,42,'S1',panel);t.fit(self.run,ds,42,'S3',panel)
            t.fit(self.run,ds,42,'S1',panel)  # idempotent completion, no second training
            for mode in ('S1','S3'):
                out=self.run/'regional'/('seed42_panel0000_'+mode)
                s=t.load(out/'summary.json');self.assertTrue(s['llm_trained']);self.assertFalse(s['test_evaluation'])
                self.assertEqual(s['training_cells_per_epoch'],10 if mode=='S1' else 30)
            a=t.checkpoint(self.run/'regional/seed42_panel0000_S1/best.pt')
            for name in ('blocks.0.qkv.weight','blocks.1.attention_out.weight'):
                torch.testing.assert_close(a['model'][name],globalstate['model'][name],rtol=0,atol=0)

    def test_end_to_end_comparison_report(self):
        policy=dict(t.POLICY);policy.update(maximum_epochs=1,patience=1)
        constructor=lambda:m.WaterUTP(width=24,heads=4,channels=2,dropout=0)
        with mock.patch.object(t,'POLICY',policy),mock.patch.object(t,'WaterUTP',constructor),mock.patch.object(m.WaterUTP,'pretrained',lambda self,path:None):
            t.prepare(self.run,self.baseline);ds=t.Dataset(self.run)
            for seed in t.SEEDS:
                t.fit(self.run,ds,seed,'global')
                for panel in ds.regional:
                    t.fit(self.run,ds,seed,'S1',panel)
                    t.fit(self.run,ds,seed,'S3',panel)
            # Supply explicit synthetic estimator predictions, never claim real RF here.
            pred=np.load(self.run/'global_seed42/validation_predictions.npy')
            for ci,code in enumerate(t.CORE):
                folder=self.baseline/'models'/code;folder.mkdir(parents=True)
                a=pred[pred['constituent']==ci]
                path=folder/'validation_predictions.npz'
                np.savez(path,records=a,ridge_pooled=a['persistence'],random_forest_pooled=a['persistence'],
                         training_station_median=a['persistence'],persistence=a['persistence'])
                t.dump(folder/'summary.json',{'output_hashes':{path.name:t.sha(path)}})
            t.report(self.run)
            s=t.load(self.run/'report/summary.json')
            self.assertEqual(s['global_models'],3);self.assertEqual(s['regional_models'],12)
            self.assertTrue(s['neural_baseline_cohort_reconciled'])
            self.assertEqual(len(t.rows(self.run/'report/paired_regional_comparisons.csv')),6)
            self.assertFalse(s['test_evaluation'])

    def test_resume_completed_epoch_without_repeating_fit(self):
        policy=dict(t.POLICY);policy.update(maximum_epochs=1,patience=1)
        constructor=lambda:m.WaterUTP(width=24,heads=4,channels=2,dropout=0)
        with mock.patch.object(t,'POLICY',policy),mock.patch.object(t,'WaterUTP',constructor),mock.patch.object(m.WaterUTP,'pretrained',lambda self,path:None):
            t.prepare(self.run,self.baseline);ds=t.Dataset(self.run);t.fit(self.run,ds,42,'global')
            folder=self.run/'global_seed42'
            before=(folder/'epochs.jsonl').read_bytes()
            (folder/'summary.json').unlink()
            t.fit(self.run,ds,42,'global')
            self.assertEqual(before,(folder/'epochs.jsonl').read_bytes())

    def test_checkpoint_tamper_refused(self):
        p=self.root/'c.pt';t.atomic_checkpoint(p,{'x':torch.ones(2)})
        with p.open('ab') as f:f.write(b'x')
        with self.assertRaisesRegex(RuntimeError,'Input changed'):t.checkpoint(p)


if __name__ == '__main__':unittest.main()
