"""Actual trainer logging/final-evaluation control flow, without model/GPU init."""
import ast,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from omegaconf import OmegaConf
from starVLA.training.trainer_utils.wandb_metrics import select_wandb_metrics

def methods():
    path=Path(__file__).resolve().parents[1]/"starVLA/training/train_starvla.py"
    tree=ast.parse(path.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="VLATrainer")
    nodes=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ("_write_shared_metrics","_log_metrics","_finalize_training")]
    ns=dict(json=json,Path=Path,select_wandb_metrics=select_wandb_metrics,dist=SimpleNamespace(get_rank=lambda:0),logger=Mock())
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),"exec"),ns)
    return ns

class FormalTrainingLoggingTest(unittest.TestCase):
    def test_final_step_logged_with_six_metric_filter_and_exact_epoch(self):
        api=methods()
        with tempfile.TemporaryDirectory() as root:
            obj=SimpleNamespace(config=OmegaConf.create({"output_dir":root,"trainer":{"logging_frequency":10,"max_train_steps":3835,"write_metrics_jsonl":True}}),completed_steps=3835,wandb_enabled=False,lr_scheduler=SimpleNamespace(get_last_lr=lambda:[1e-6]),data_stream=SimpleNamespace(total_batches_consumed=15340),vla_train_dataloader=range(7670),total_batch_size=128)
            obj._write_shared_metrics=lambda data:api['_write_shared_metrics'](obj,data)
            api['_log_metrics'](obj,{'action_loss':.2,'wm_loss':.1,'subtask_loss':.05,'diagnostic_unwanted':7})
            row=json.loads((Path(root)/'metrics.jsonl').read_text())
            self.assertEqual(set(row['metrics']),{'action_loss','wm_loss','subtask_loss','learning_rate'})
            self.assertEqual(row['step'],3835)
            self.assertEqual(json.loads((Path(root)/'training_progress.json').read_text())['epoch'],2.0)

    def test_final_evaluation_runs_once_unless_interval_already_evaluated(self):
        api=methods()
        for steps,expected_eval in ((3835,1),(1918,0)):
            obj=SimpleNamespace(config=OmegaConf.create({'trainer':{'eval_interval':1918,'eval_at_end':True,'save_interval':500,'save_final_model':False}}),completed_steps=steps,vla_eval_dataloader=[],evaluate=Mock(),_save_checkpoint=Mock(),wandb_enabled=False,accelerator=SimpleNamespace(is_main_process=True,wait_for_everyone=Mock()))
            api['_finalize_training'](obj)
            self.assertEqual(obj.evaluate.call_count,expected_eval)
            obj._save_checkpoint.assert_called_once()
