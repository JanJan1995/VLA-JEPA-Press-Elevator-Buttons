"""The classifier consumes one current state via the same encoder as DiT."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from starVLA.model.modules.action_model.GR00T_ActionHeader import MLP
from starVLA.model.modules.subtask_head import StateAwareSubtaskHead
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils
from test_subtask_model_contract import model_shell, TinyQwen
from test_vjepa_p0_semantics import minimal_action_head


class ActionProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(9, 768)

    def forward(self, actions, timesteps):
        return self.projection(actions)


class TemporalMixer(nn.Module):
    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        return hidden_states + hidden_states.mean(1, keepdim=True) + encoder_hidden_states.mean((1, 2))[:, None, None]


def state_model_shell():
    model = model_shell()
    model.qwen_vl_interface = TinyQwen(hidden_dim=2048)
    head = minimal_action_head()
    head.config = SimpleNamespace(add_pos_embed=False, state_dim=9, action_dim=9, action_horizon=7)
    head.input_embedding_dim = 768
    head.state_encoder = MLP(input_dim=9, hidden_dim=2048, output_dim=768)
    head.action_encoder = ActionProjection()
    head.future_tokens = nn.Embedding(2, 768)
    head.model = TemporalMixer()
    head.action_decoder = nn.Linear(768, 9)
    head.action_horizon = 7
    head.num_inference_timesteps = 1
    model.action_model = head
    model.subtask_use_state = True
    model.subtask_head = StateAwareSubtaskHead(qwen_dim=2048, state_dim=768, hidden_dim=512, num_classes=3)
    model.future_action_window_size = 6
    model.config.trainer.repeated_diffusion_steps = 4
    return model


def example():
    return {'image': [], 'video': np.zeros((2, 4, 16, 16, 3), dtype=np.uint8),
            'lang': 'Press the button', 'stage_dense': 1,
            'state': np.array([[.1, .2, .3, 1., 0., 0., 0., 1., 0.]], dtype=np.float32),
            'action': np.zeros((7, 9), dtype=np.float32)}


class StateAwareSubtaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_production_head_is_2816_to_512_to_3_and_has_no_encoder_copy(self):
        model = state_model_shell()
        linears = [module for module in model.subtask_head.modules() if isinstance(module, nn.Linear)]
        self.assertEqual([(module.in_features, module.out_features) for module in linears], [(2816, 512), (512, 3)])
        encoder_keys = [name for name in model.state_dict() if 'state_encoder' in name]
        self.assertTrue(encoder_keys)
        self.assertTrue(all(name.startswith('action_model.state_encoder.') for name in encoder_keys))
        shared = next(model.action_model.state_encoder.parameters())
        owners = [name for name, param in model.named_parameters(remove_duplicate=False) if param is shared]
        self.assertEqual(len(owners), 1)

    def test_current_state_changes_logits_future_actions_do_not_and_gradient_reaches_shared_encoder(self):
        model = state_model_shell()
        original = example()
        output = model([original], return_subtask_logits=True)
        changed_future = dict(original, action=np.full((7, 9), 50., dtype=np.float32),
                              future_state=np.full((7, 9), 80., dtype=np.float32))
        future_output = model([changed_future], return_subtask_logits=True)
        torch.testing.assert_close(output['subtask_logits'], future_output['subtask_logits'], rtol=0, atol=0)
        changed_current = dict(original, state=original['state'].copy())
        changed_current['state'][0, 0] += 1.
        altered = model([changed_current], return_subtask_logits=True)
        self.assertGreater(float((altered['subtask_logits'] - output['subtask_logits']).abs().max()), 1e-7)
        output['subtask_loss'].backward()
        gradients = [p.grad for p in model.action_model.state_encoder.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0.)

    def test_diffusion_repetition_reuses_state_features_and_does_not_repeat_classification(self):
        model = state_model_shell()
        encoder_batches, classifier_batches, action_batches = [], [], []
        handles = [
            model.action_model.state_encoder.register_forward_pre_hook(lambda module, args: encoder_batches.append(args[0].shape[0])),
            model.subtask_head.register_forward_pre_hook(lambda module, args: classifier_batches.append(args[0].shape[0])),
            model.action_model.register_forward_pre_hook(lambda module, args, kwargs: action_batches.append(kwargs['state_features'].shape[0]), with_kwargs=True),
        ]
        model([example(), example()], return_subtask_logits=True)
        for handle in handles:
            handle.remove()
        self.assertEqual(encoder_batches, [2])
        self.assertEqual(classifier_batches, [2])
        self.assertEqual(action_batches, [8])

    def test_train_and_predict_classification_agree_for_identical_current_state(self):
        model = state_model_shell().eval()
        sample = example()
        output = model([sample], return_subtask_logits=True)
        prediction = model.predict_action([[]], [sample['lang']], state=sample['state'][None], return_subtask_logits=True)
        np.testing.assert_allclose(prediction['subtask_logits'], output['subtask_logits'].detach().numpy(), atol=1e-6)

    def test_missing_or_future_trajectory_state_is_rejected(self):
        model = state_model_shell()
        sample = example()
        del sample['state']
        with self.assertRaises(ValueError):
            model([sample])
        with self.assertRaises(ValueError):
            model.predict_action([[]], ['Press button'])
        for bad_state in (torch.zeros(1, 7, 9), torch.zeros(1, 1, 8), torch.full((1, 1, 9), float('nan'))):
            with self.subTest(shape=bad_state.shape), self.assertRaises(ValueError):
                model.action_model.encode_state(bad_state, batch_size=1)

    def test_bfloat16_state_and_hidden_keep_finite_shared_gradients(self):
        model = state_model_shell()
        model.action_model.state_encoder.to(dtype=torch.bfloat16)
        model.subtask_head.to(dtype=torch.bfloat16)
        state = torch.randn(2, 1, 9, requires_grad=True)
        features = model.action_model.encode_state(state, batch_size=2)
        hidden = torch.randn(2, 3, 2048, requires_grad=True)
        logits = model._subtask_logits(hidden, torch.tensor([[10, 11, 99], [10, 11, 99]]), state_features=features)
        self.assertEqual(logits.dtype, torch.bfloat16)
        torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0, 2])).backward()
        self.assertTrue(torch.isfinite(state.grad).all())
        self.assertGreater(float(state.grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_new_state_head_strict_resume_and_old_hidden_only_head_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.pt'
            source = state_model_shell()
            torch.save(source.state_dict(), path)
            target = state_model_shell()
            TrainerUtils.load_pretrained_backbones(target, str(path), None)
            for name, param in source.state_dict().items():
                torch.testing.assert_close(target.state_dict()[name], param)
            source.subtask_head = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 1024), nn.GELU(), nn.Linear(1024, 3))
            torch.save(source.state_dict(), path)
            with self.assertRaises(RuntimeError):
                TrainerUtils.load_pretrained_backbones(state_model_shell(), str(path), None)


if __name__ == '__main__':
    unittest.main()
