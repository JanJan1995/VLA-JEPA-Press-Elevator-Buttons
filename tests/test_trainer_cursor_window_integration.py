"""Execute actual trainer control flow against real prepared CPU data streams."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from accelerate.data_loader import prepare_data_loader
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from starVLA.training.trainer_utils.resumable_data import ResumableDataIterator
from starVLA.training.trainer_utils.window_normalization import WindowNormalization


def methods():
    source = Path(__file__).resolve().parents[1] / 'starVLA/training/train_starvla.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VLATrainer')
    chosen = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('train', '_load_checkpoint', '_save_checkpoint')]
    namespace = dict(torch=torch, json=json, Path=Path, os=__import__('os'), time=time,
                     dist=SimpleNamespace(is_initialized=lambda:False),
                     WindowNormalization=WindowNormalization, assert_resume_identity=lambda *a:None,
                     tqdm=lambda **kw:Mock())
    exec(compile(ast.fix_missing_locations(ast.Module(body=chosen,type_ignores=[])),str(source),'exec'), namespace)
    return namespace


def sample(index):
    return {'index':index, 'action_loss_valid':[True]*7,
            'video_frame_valid':[[index % 2 == 0]*4]*2, 'sarm_weight':float(index+1)}


def stream():
    loader = prepare_data_loader(DataLoader([sample(i) for i in range(5)],batch_size=1,shuffle=True,collate_fn=list),
                                 num_processes=1,process_index=0,use_seedable_sampler=True,data_seed=42,put_on_device=False)
    return ResumableDataIterator(loader,world_size=1,gradient_accumulation_steps=4,per_device_batch_size=1,data_seed=42)


def fixture(root):
    cfg = OmegaConf.create({'output_dir':str(root), 'framework':{'action_model':{'future_action_window_size':6}},
        'trainer':{'gradient_accumulation_steps':4,'max_train_steps':3,'sample_weighting':{'epsilon':1e-6},
        'eval_interval':0,'save_interval':2,'save_checkpoints':True,'export_deployment_checkpoints':False}})
    def save_state(path, **kwargs): Path(path).mkdir(parents=True,exist_ok=True)
    accelerator = SimpleNamespace(num_processes=1,is_main_process=True,is_local_main_process=False,
        sync_gradients=False,device=torch.device('cpu'),save_state=Mock(side_effect=save_state),
        load_state=Mock(),print=Mock(),wait_for_everyone=Mock())
    return SimpleNamespace(config=cfg,accelerator=accelerator,data_stream=stream(),completed_steps=0,
        optimizer_contract={"fixture": True},checkpoint_dir=str(Path(root)/'checkpoints'),sample_weighting_enabled=True,vla_eval_dataloader=None)


class TrainerCursorWindowIntegrationTest(unittest.TestCase):
    def test_real_train_prefetches_full_windows_across_epochs_and_logs_objective(self):
        api=methods()
        with TemporaryDirectory() as root:
            obj=fixture(root); batches=[]; logs=[]; checkpoints=[]
            obj._log_training_config=lambda:None
            obj._create_data_iterators=obj.data_stream.initialize
            obj._get_next_batch=lambda:next(obj.data_stream)
            def step(batch):
                batches.append(batch)
                self.assertEqual(obj.data_stream.total_batches_consumed, ((len(batches)-1)//4+1)*4)
                index=batch[0]['index']
                output={'action_loss':torch.tensor([float(index+2)]), 'wm_loss':torch.tensor(float(index+1) if index%2==0 else 0.), 'subtask_loss':torch.tensor(float(index))}
                losses=obj._window_normalization.losses(output,batch)
                obj.accelerator.sync_gradients=len(batches)%4==0
                return {key:value.item() for key,value in losses.items()}
            obj._train_step=step
            obj._log_metrics=lambda row:logs.append(row)
            def save():
                api['_save_checkpoint'](obj)
                checkpoints.append(json.loads((Path(obj.checkpoint_dir)/f'steps_{obj.completed_steps}'/'trainer_state.json').read_text()))
            obj._save_checkpoint=save; obj._finalize_training=save
            api['train'](obj)
            self.assertEqual(len(batches),12)
            self.assertEqual(obj.completed_steps,3)
            self.assertEqual(obj.data_stream.state_dict()['epoch'],2)
            self.assertEqual([row['steps'] for row in checkpoints],[2,3])
            for update,row in enumerate(logs):
                self.assertEqual(row['sample_count'],4)
                self.assertEqual(row['action_valid_samples'],4)
                indices=[batch[0]['index'] for batch in batches[update*4:(update+1)*4]]
                expected=sum((i+2)*(i+1) for i in indices)/sum(i+1 for i in indices)
                self.assertAlmostEqual(row['action_loss'],expected,places=6)
                valid=[i for i in indices if i%2==0]
                self.assertAlmostEqual(row['wm_loss'],sum(i+1 for i in valid)/len(valid),places=6)
                self.assertAlmostEqual(row['subtask_loss'],sum(indices)/4,places=6)

    def test_resume_rejects_old_or_inconsistent_checkpoint_before_loading_weights(self):
        api=methods()
        with TemporaryDirectory() as root:
            obj=fixture(root); checkpoint=Path(root)/'resume';checkpoint.mkdir()
            for _ in range(4):next(obj.data_stream)
            good={'optimizer_contract':obj.optimizer_contract,'steps':1,'training_semantics':'global_window_v1_cross_epoch','data_cursor':obj.data_stream.state_dict()}
            for metadata in ({'steps':1}, {**good,'data_cursor':None}, {**good,'steps':2}, {**good,'optimizer_contract': {'different':True}}):
                fresh=fixture(root)
                (checkpoint/'trainer_state.json').write_text(json.dumps(metadata))
                with self.assertRaises(ValueError):api['_load_checkpoint'](fresh,str(checkpoint))
                fresh.accelerator.load_state.assert_not_called()
            (checkpoint/'trainer_state.json').write_text(json.dumps(good))
            fresh=fixture(root);api['_load_checkpoint'](fresh,str(checkpoint))
            fresh.accelerator.load_state.assert_called_once_with(str(checkpoint))
            self.assertEqual(fresh.completed_steps,1)
            self.assertEqual(next(fresh.data_stream)[0]['index'],next(obj.data_stream)[0]['index'])

    def test_save_rejects_prefetched_untrained_window_before_serializing(self):
        api=methods()
        with TemporaryDirectory() as root:
            obj=fixture(root)
            for _ in range(4): next(obj.data_stream)
            with self.assertRaisesRegex(RuntimeError,'prefetched'):api['_save_checkpoint'](obj)
            obj.accelerator.save_state.assert_not_called()

    def test_real_train_rejects_early_optimizer_boundary(self):
        api=methods()
        with TemporaryDirectory() as root:
            obj=fixture(root)
            obj._log_training_config=lambda:None
            obj._create_data_iterators=obj.data_stream.initialize
            obj._get_next_batch=lambda:next(obj.data_stream)
            def step(batch):
                obj.accelerator.sync_gradients=True
                return {'action_loss':1.}
            obj._train_step=step
            with self.assertRaisesRegex(RuntimeError,'Optimizer update boundary'):api['train'](obj)
            self.assertEqual(obj.completed_steps,0)
            obj.accelerator.save_state.assert_not_called()


if __name__=='__main__':unittest.main()
