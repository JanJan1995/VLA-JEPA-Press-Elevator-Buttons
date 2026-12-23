"""Real optimizer-group builder must survive serializer key-order changes."""
import ast
from copy import deepcopy
from pathlib import Path
import unittest

import torch
from torch import nn
from omegaconf import OmegaConf
import yaml


def build_groups(model, cfg):
    path=Path(__file__).resolve().parents[1]/'starVLA/training/trainer_utils/trainer_tools.py'
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='build_param_lr_groups')
    namespace={}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),namespace)
    return namespace['build_param_lr_groups'](model,cfg)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.qwen_vl_interface=nn.Sequential(nn.Linear(2,4),nn.Linear(4,3))
        self.action_model=nn.Sequential(nn.Linear(3,5),nn.Linear(5,2))
        self.vj_encoder=nn.Linear(2,2)
        self.vj_predictor=nn.Linear(2,2)
        self.subtask_head=nn.Linear(2,3)


def config(order=('qwen_vl_interface','action_model','base')):
    rates={'qwen_vl_interface':1e-5,'action_model':1e-4,'base':3e-5}
    return OmegaConf.create({'trainer':{'learning_rate':{key:rates[key] for key in order},'freeze_modules':'vj_encoder'}})


def signature(model, groups):
    names={id(parameter):name for name,parameter in model.named_parameters()}
    return [(group['name'],group['lr'],[(names[id(p)],tuple(p.shape)) for p in group['params']]) for group in groups]


class OptimizerParamGroupOrderTest(unittest.TestCase):
    def test_yaml_sorted_keys_keep_same_order_names_shapes_and_parameter_identity(self):
        model=ToyModel();cfg=config()
        roundtrip=OmegaConf.create(yaml.safe_load(yaml.safe_dump(OmegaConf.to_container(cfg),sort_keys=True)))
        first,second=build_groups(model,cfg),build_groups(model,roundtrip)
        self.assertEqual(signature(model,first),signature(model,second))
        self.assertEqual([g['name'] for g in first],['action_model','qwen_vl_interface','base'])
        self.assertEqual([[id(p) for p in g['params']] for g in first],[[id(p) for p in g['params']] for g in second])
        self.assertEqual([name for name,_ in signature(model,first)[-1][2]],['vj_predictor.weight','vj_predictor.bias','subtask_head.weight','subtask_head.bias'])

    def test_actual_adamw_reload_and_next_update_match_despite_mapping_reorder(self):
        torch.manual_seed(4);model=ToyModel()
        optimizer=torch.optim.AdamW(build_groups(model,config()))
        for p in model.parameters():p.grad=torch.ones_like(p)*.3
        optimizer.step();optimizer.zero_grad()
        restored=ToyModel();restored.load_state_dict(model.state_dict())
        resumed=torch.optim.AdamW(build_groups(restored,config(('base','action_model','qwen_vl_interface'))))
        resumed.load_state_dict(deepcopy(optimizer.state_dict()))
        for left,right in zip(model.parameters(),restored.parameters()):
            left.grad=torch.full_like(left,.7);right.grad=torch.full_like(right,.7)
        optimizer.step();resumed.step()
        for (name,left),(_,right) in zip(model.named_parameters(),restored.named_parameters()):
            torch.testing.assert_close(left,right,rtol=0,atol=0,msg=name)

    def test_nested_paths_rejected_regardless_of_mapping_order(self):
        for names in (('qwen_vl_interface','qwen_vl_interface.0'),('qwen_vl_interface.0','qwen_vl_interface')):
            cfg=OmegaConf.create({'trainer':{'learning_rate':{name:1e-4 for name in names}}})
            with self.assertRaisesRegex(ValueError,'Overlapping'):build_groups(ToyModel(),cfg)

    def test_shared_parameter_alias_groups_rejected(self):
        model=ToyModel();model.action_model=model.qwen_vl_interface
        with self.assertRaisesRegex(ValueError,'shares parameters'):build_groups(model,config())


if __name__=='__main__':unittest.main()
