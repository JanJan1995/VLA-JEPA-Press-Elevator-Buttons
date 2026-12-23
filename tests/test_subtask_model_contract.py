"""Exercise training/inference subtask readout and strict checkpoint compatibility."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from omegaconf import OmegaConf

from starVLA.model.framework.VLA_JEPA import VLA_JEPA
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


class TinyQwen(nn.Module):
    def __init__(self, hidden_dim=8):
        super().__init__()
        self.hidden = nn.Parameter(torch.arange(3 * hidden_dim, dtype=torch.float32).reshape(3, hidden_dim) / (3 * hidden_dim))
        self.prompts = []

    def build_qwenvl_inputs(self, images, instructions, prompt_replace_dict, prompt_template):
        self.prompts.append(prompt_template)
        return {'input_ids': torch.tensor([[10, 11, 99]] * len(instructions))}

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(hidden_states=[self.hidden.unsqueeze(0).expand(input_ids.shape[0], -1, -1)])


class TinyAction(nn.Module):
    def predict_action(self, tokens, state=None, state_features=None):
        return tokens.new_zeros(tokens.shape[0], 7, 9)


def model_shell():
    model = VLA_JEPA.__new__(VLA_JEPA)
    nn.Module.__init__(model)
    model.config = OmegaConf.create({'datasets': {'vla_data': {'CoT_prompt': '{actions} {e_actions} {subtask}'},
                                                 'video_data': {'CoT_prompt': '{actions} {subtask}'}},
                                    'trainer': {'wm_loss_weight': .1}})
    model.vj_encoder = nn.Linear(1, 1)
    model.vj_encoder.config = SimpleNamespace(model_type='vjepa21')
    model.vj_predictor = nn.Linear(1, 1)
    model.qwen_vl_interface = TinyQwen()
    model.action_model = TinyAction()
    model.subtask_enabled = True
    model.subtask_use_state = False
    model.subtask_token = '<|subtask|>'
    model.subtask_token_id = 99
    model.subtask_loss_weight = .1
    model.subtask_head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 3))
    model.action_token_ids = [10]
    model.embodied_action_token_id = 11
    model.replace_prompt = '<|action_0|>'
    model.embodied_replace_prompt = '<|embodied_action|>'
    model._compute_world_model_loss = lambda video, queries, valid: queries.sum() * 0
    return model


class SubtaskModelContractTest(unittest.TestCase):
    def test_train_and_predict_use_exactly_one_trailing_readout_token(self):
        model = model_shell()
        examples = [{'image': [], 'video': np.zeros((2, 4, 16, 16, 3), dtype=np.uint8),
                     'lang': 'Press the button', 'stage_dense': 0, 'future_stage_dense': 2}]
        output = model(examples, return_subtask_logits=True)
        prediction = model.predict_action([[]], ['Press the button'], return_subtask_logits=True)
        for prompt in model.qwen_vl_interface.prompts:
            self.assertEqual(prompt.count('<|subtask|>'), 1)
            self.assertTrue(prompt.endswith('<|subtask|>'))
            self.assertNotIn('stage_dense', prompt)
        np.testing.assert_allclose(prediction['subtask_logits'], output['subtask_logits'].detach().numpy())
        expected = torch.nn.functional.cross_entropy(output['subtask_logits'], torch.tensor([0])) * .1
        torch.testing.assert_close(output['subtask_loss'], expected)
        examples[0]['future_stage_dense'] = 1
        actual = model(examples, return_subtask_logits=True)
        torch.testing.assert_close(actual['subtask_loss'], output['subtask_loss'])
        examples[0]['stage_dense'] = 1
        actual = model(examples, return_subtask_logits=True)
        expected = torch.nn.functional.cross_entropy(actual['subtask_logits'], torch.tensor([1])) * .1
        torch.testing.assert_close(actual['subtask_loss'], expected)

    def test_missing_or_duplicate_readout_tokens_are_rejected(self):
        model = model_shell()
        hidden = torch.randn(1, 3, 8)
        for ids in ([[10, 11, 12]], [[99, 11, 99]]):
            with self.assertRaises(ValueError):
                model._subtask_logits(hidden, torch.tensor(ids))
        prompt = model._task_prompt('{actions} <|subtask|> {subtask} <|subtask|>')
        self.assertEqual(prompt.count('<|subtask|>'), 1)
        self.assertTrue(prompt.endswith('<|subtask|>'))

    def test_bfloat16_head_accepts_float_hidden_and_backpropagates_finite_gradient(self):
        model = model_shell()
        model.subtask_head.to(dtype=torch.bfloat16)
        hidden = torch.randn(2, 3, 8, requires_grad=True)
        logits = model._subtask_logits(hidden, torch.tensor([[10, 11, 99], [10, 11, 99]]))
        self.assertEqual(logits.dtype, torch.bfloat16)
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0, 2]))
        loss.backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertGreater(float(hidden.grad[:, 2].abs().sum()), 0.)
        self.assertEqual(float(hidden.grad[:, :2].abs().sum()), 0.)

    def test_new_head_full_resume_is_strict_and_legacy_transfer_leaves_head_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'state.pt'
            source = model_shell()
            torch.save(source.state_dict(), checkpoint)
            restored = model_shell()
            TrainerUtils.load_pretrained_backbones(restored, str(checkpoint), None)
            for key, value in source.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value)
            legacy = {key: value for key, value in source.state_dict().items() if not key.startswith('subtask_head.')}
            torch.save(legacy, checkpoint)
            with self.assertRaises(RuntimeError):
                TrainerUtils.load_pretrained_backbones(model_shell(), str(checkpoint), None)
            transferred = model_shell()
            head_before = {key: value.clone() for key, value in transferred.subtask_head.state_dict().items()}
            TrainerUtils.load_pretrained_backbones(transferred, str(checkpoint), 'vj_predictor')
            for key, value in transferred.subtask_head.state_dict().items():
                torch.testing.assert_close(value, head_before[key])


if __name__ == '__main__':
    unittest.main()
