"""CPU-only, deterministic evidence for the read-only 2026-10-10 model audit."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]

def extract(path, name):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    return ast.unparse(node)

namespace = {'torch': torch}
exec(extract('starVLA/model/modules/world_model/loss_utils.py', 'masked_temporal_mean'), namespace)
exec(extract('starVLA/model/modules/world_model/vj2_modules.py', 'rotate_queries_or_keys'), namespace)
valid = torch.ones(1, 1, dtype=torch.bool)
p = torch.tensor([[[1.003, 1.004, 1.005]]])
v = torch.ones_like(p)
actual = namespace['masked_temporal_mean'](((p.bfloat16()-v.bfloat16())**2).mean(-1), valid).item()
ideal = ((p-v)**2).mean().item()
result = {'flow_residual': {'bf16_then_fp32_reduce':actual, 'fp32':ideal, 'ratio':actual/ideal}}

tree = ast.parse((ROOT / 'starVLA/model/modules/action_model/GR00T_ActionHeader.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlowmatchingActionHead')
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('configure_action_normalization_stats', '_denormalize_action_for_geometry', 'sample_time')]
for method in methods:
    exec(ast.unparse(method), namespace)
class Head(nn.Module):
    configure_action_normalization_stats = namespace['configure_action_normalization_stats']
    _denormalize_action_for_geometry = namespace['_denormalize_action_for_geometry']
    sample_time = namespace['sample_time']
    def __init__(self):
        super().__init__()
        self.action_dim = 9
        self.rotation_loss_enabled = True
        self.rotation_start_dim = 3
        self.rotation_dim = 6
        self.register_buffer('_action_norm_low', torch.empty(0), persistent=False)
        self.register_buffer('_action_norm_high', torch.empty(0), persistent=False)
        self.beta_dist = torch.distributions.Beta(1.5, 1.)
        self.config = SimpleNamespace(noise_s=.999)

h = Head()
h.configure_action_normalization_stats({'min':[0.]*3+[.9985]*6,'max':[1.]*3+[.999]*6,'mask':[True]*9})
x = torch.zeros(1,1,9,requires_grad=True)
def buffer_measurement():
    x.grad = None
    h._denormalize_action_for_geometry(x).sum().backward()
    return {'low':h._action_norm_low[3].item(),'high':h._action_norm_high[3].item(),'gradient':x.grad[0,0,3].item()}
result['synthetic_narrow_stats'] = {'before':buffer_measurement()}
h.bfloat16()
result['synthetic_narrow_stats']['after_bfloat16'] = buffer_measurement()
result['sample_time'] = {}
for dtype in (torch.float32, torch.bfloat16):
    torch.manual_seed(9)
    t = h.sample_time(1_000_000, 'cpu', dtype)
    result['sample_time'][str(dtype)] = {'min':t.min().item(),'max':t.max().item(),'negative_count':int((t<0).sum()),'zero_count':int((t==0).sum()),'unique_values':t.unique().numel(),'minimum_bucket':int((t*1000).long().min())}

torch.manual_seed(3)
x = torch.randn(2,8,24,42)
y = namespace['rotate_queries_or_keys'](x, torch.arange(24).float())
ratios = y.norm(dim=-1)/x.norm(dim=-1)
result['legacy_rope'] = {'norm_ratio_min':ratios.min().item(),'norm_ratio_max':ratios.max().item(),'norm_difference_max':(y.norm(dim=-1)-x.norm(dim=-1)).abs().max().item()}
result['notes'] = ['Actual production functions are AST-extracted; no model weights or GPU used.', 'Narrow statistics are synthetic trigger evidence, not the current dataset.', 'Relative residual error does not establish task degradation.']
output = ROOT / 'docs/audit_20261010/model_numerics_raw.json'
output.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
