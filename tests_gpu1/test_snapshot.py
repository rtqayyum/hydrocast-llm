import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import gpu1 as g


class SnapshotTests(unittest.TestCase):
    def test_whole_workspace_remains_after_source_removed(self):
        with tempfile.TemporaryDirectory() as td:
            top=Path(td);root=top/'cpu';old=root/'results/reference_gpt2_water_3129357'
            old.mkdir(parents=True)
            sources={}
            for name in g.SOURCES:
                (old/name).write_text('# immutable source\n');sources[name]=g.sha(old/name)
            for name,value in [('policy.json',{'model':'toy'}),('panels.json',['a']),('regional_panels.json',['a']),('backbone.json',{})]:g.dump(old/name,value)
            (old/'gpt2_model.safetensors').write_bytes(b'fake-pretrained-for-copy-test')
            (old/'tiles').mkdir();(old/'tiles/tile_00000.npz').write_bytes(b'fake-tile-for-copy-test')
            baseline=root/'baseline';(baseline/'report').mkdir(parents=True);(baseline/'models/TEMP').mkdir(parents=True)
            g.dump(baseline/'report/summary.json',{'status':'baseline_complete'})
            (baseline/'models/TEMP/validation_predictions.npz').write_bytes(b'matched-predictions')
            contract=root/'contract';contract.mkdir();g.dump(contract/'summary.json',{'status':'contract_complete'})
            data=dict(model='toy',baseline=str(baseline),contract=str(contract),training_cells=33,validation_cells=12,
                baseline_summary_sha256=g.sha(baseline/'report/summary.json'),contract_summary_sha256=g.sha(contract/'summary.json'),
                tiles=[{'file':'tiles/tile_00000.npz','sha256':g.sha(old/'tiles/tile_00000.npz')}])
            g.dump(old/'dataset.json',data)
            g.dump(old/'preparation_complete.json',dict(dataset_sha256=g.sha(old/'dataset.json'),backbone_sha256=g.sha(old/'gpt2_model.safetensors'),source_hashes=sources))
            for seed in g.SEEDS:
                folder=old/('global_seed%d'%seed);folder.mkdir()
                identity=dict(dataset_sha256=g.sha(old/'dataset.json'),policy_sha256=g.sha(old/'policy.json'),seed=seed,mode='global',panel=None,model_id='toy')
                state=dict(identity=identity,model={'weight':torch.tensor([1.0])})
                g.save_checkpoint(folder/'initial.pt',state)
                g.save_checkpoint(folder/'best.pt',dict(**state,epoch=4,validation_mse=0.2))
                g.save_checkpoint(folder/'last.pt',dict(**state,next_epoch=5,best=0.2,bad=1,torch_rng=torch.get_rng_state(),optimizer={}))
            output=top/'gpu/runs/gpu_1'
            with patch.object(g,'SOURCES',sources):g.snapshot(root,output)
            self.assertEqual(g.load(output/'gpu_copy_complete.json')['training_cells'],33)
            self.assertEqual(g.load(output/'dataset.json')['baseline'],str(output/'baseline_copy'))
            # Removal is restricted to this synthetic temporary test fixture.
            shutil.rmtree(root)
            self.assertTrue((output/'baseline_copy/models/TEMP/validation_predictions.npz').is_file())
            self.assertEqual((output/'tiles/tile_00000.npz').read_bytes(),b'fake-tile-for-copy-test')
            self.assertFalse(any(p.is_symlink() for p in output.rglob('*')))
            for seed in g.SEEDS:
                s=g.checked_checkpoint(output/('global_seed%d'%seed)/'last.pt')
                self.assertEqual(s['identity']['dataset_sha256'],g.sha(output/'dataset.json'))
                self.assertEqual(s['next_epoch'],5)


if __name__=='__main__':unittest.main()
