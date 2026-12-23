"""Valid-sample denominators, pair-weighted evaluation, and FP32 loss reductions."""
import ast
import contextlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from torch import nn
from omegaconf import OmegaConf

from starVLA.training.trainer_utils.loss_aggregation import (
    action_sample_validity, valid_sample_mean, wm_valid_pair_count,
)
from starVLA.training.trainer_utils.window_normalization import WindowNormalization
from starVLA.training.trainer_utils.evaluation_rng import isolated_evaluation
from starVLA.model.modules.world_model.loss_utils import masked_temporal_mean, masked_world_model_loss


class ValidAggregationTest(unittest.TestCase):
    def test_invalid_tail_examples_do_not_dilute_valid_sample_mean(self):
        values = torch.tensor([2., 8., 0., float('nan')], requires_grad=True)
        valid = torch.tensor([True, True, False, False])
        loss = valid_sample_mean(values, valid)
        self.assertEqual(float(loss), 5.)
        loss.backward()
        torch.testing.assert_close(values.grad, torch.tensor([.5, .5, 0., 0.]))

    def test_rabc_denominator_only_contains_supervised_weights(self):
        values = torch.tensor([2., 8., float('nan')], requires_grad=True)
        weights = torch.tensor([1., 3., 1e8])
        loss = valid_sample_mean(values, torch.tensor([True, True, False]), weights)
        self.assertEqual(float(loss), 6.5)
        loss.backward()
        torch.testing.assert_close(values.grad, torch.tensor([.25, .75, 0.]))

    def test_all_invalid_and_all_zero_weights_are_differentiable_zero(self):
        for valid, weights in (([False, False], [1., 2.]), ([True, True], [0., 0.])):
            values = torch.tensor([2., 8.], requires_grad=True)
            loss = valid_sample_mean(values, torch.tensor(valid), torch.tensor(weights))
            self.assertEqual(float(loss), 0.)
            loss.backward()
            torch.testing.assert_close(values.grad, torch.zeros(2))

    def test_effective_action_mask_overrides_raw_and_uses_training_horizon(self):
        examples = [
            {'action_loss_valid': [False, True], 'action_is_pad': [True, True]},
            {'action_is_pad': [False, True]},
            {'action': np.zeros((2, 9))},
            {'action_loss_valid': [False, False]},
        ]
        torch.testing.assert_close(action_sample_validity(examples), torch.tensor([True, True, True, False]))
        torch.testing.assert_close(action_sample_validity(examples, action_horizon=1), torch.tensor([True, False, True, False]))

    def test_wm_counts_valid_adjacent_tubelet_pairs_not_samples(self):
        full = np.ones((2, 6), dtype=bool)
        last_invalid = full.copy()
        last_invalid[1, 5] = False
        no_valid_pair = full.copy()
        no_valid_pair[0, 2] = False
        examples = [{'video_frame_valid': full}, {'video_frame_valid': last_invalid},
                    {'video_frame_valid': no_valid_pair}, {'video_is_pad': ~last_invalid}]
        self.assertEqual(wm_valid_pair_count(examples), 4)  # 2 + 1 + 0 + 1

    def test_half_and_bfloat_losses_reduce_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = torch.full((2, 7), 60000., dtype=dtype, requires_grad=True)
                mean = masked_temporal_mean(values, torch.ones_like(values, dtype=torch.bool))
                self.assertEqual(mean.dtype, torch.float32)
                torch.testing.assert_close(mean, values.float().mean(-1))
                pred = torch.full((2, 1, 4, 8), 60000., dtype=dtype, requires_grad=True)
                target = torch.full_like(pred, -60000.)
                loss = masked_world_model_loss(pred, target, torch.ones(2, 1, dtype=torch.bool))
                self.assertEqual(loss.dtype, torch.float32)
                torch.testing.assert_close(loss, (pred.float() - target.float()).abs().mean())
                self.assertTrue(torch.isfinite(loss))
                (mean.mean() + loss).backward()
                self.assertTrue(torch.isfinite(values.grad).all())
                self.assertTrue(torch.isfinite(pred.grad).all())


def trainer_method(name):
    """Compile the real method, without importing module-level Accelerator setup."""
    source = Path(__file__).resolve().parents[1] / 'starVLA/training/train_starvla.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'VLATrainer')
    method = next(node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == name)
    method.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = dict(torch=torch, np=np, json=json, Path=Path, isolated_evaluation=isolated_evaluation,
                     action_sample_validity=action_sample_validity, valid_sample_mean=valid_sample_mean,
                     wm_valid_pair_count=wm_valid_pair_count,
                     dist=SimpleNamespace(all_reduce=lambda *args, **kwargs: None, ReduceOp=SimpleNamespace(SUM=None)))
    exec(compile(module, str(source), 'exec'), namespace)
    return namespace[name]


class LossFixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.reductions = []

    def forward(self, examples, action_loss_reduction=None, **kwargs):
        self.reductions.append(action_loss_reduction)
        values = torch.tensor([sample['test_loss'] for sample in examples]) * self.scale
        return {'action_loss': values, 'action_flow_loss': values,
                'wm_loss': self.scale * examples[0]['test_wm_loss']}


def sample(loss, valid=True, weight=1., wm_valid=True, wm_loss=0.):
    return {'action_loss_valid': np.full(7, valid), 'video_frame_valid': np.full((2, 4), wm_valid),
            'sarm_weight': weight, 'sarm_progress_delta': .1, 'test_loss': loss, 'test_wm_loss': wm_loss}


def trainer_fixture(weighting):
    model = LossFixtureModel()
    config = OmegaConf.create({'framework': {'action_model': {'future_action_window_size': 6}},
                              'trainer': {'gradient_clipping': None, 'sample_weighting': {'epsilon': 1e-6}}})
    accelerator = SimpleNamespace(device=torch.device('cpu'), is_main_process=False, sync_gradients=True,
                                  accumulate=lambda model: contextlib.nullcontext(), backward=lambda loss: loss.backward(),
                                  wait_for_everyone=lambda: None)
    return SimpleNamespace(model=model, config=config, accelerator=accelerator,
                           optimizer=torch.optim.SGD(model.parameters(), lr=0.), lr_scheduler=Mock(),
                           sample_weighting_enabled=weighting, completed_steps=0)


class TrainerAggregationIntegrationTest(unittest.TestCase):
    def test_train_ra_and_non_ra_ignore_all_invalid_examples(self):
        method = trainer_method('_train_step')
        for weighting, expected in ((False, 5.), (True, 6.5)):
            with self.subTest(weighting=weighting):
                trainer = trainer_fixture(weighting)
                batch = [sample(2., weight=1.), sample(8., weight=3.), sample(0., valid=False, weight=100.)]
                trainer._window_normalization = WindowNormalization.from_batches([batch], 7, weighting, 'cpu')
                result = method(trainer, batch)
                self.assertEqual(result['action_loss'], expected)
                self.assertEqual(result['action_valid_samples'], 2)
                self.assertEqual(trainer.model.reductions, ['none'])
                self.assertAlmostEqual(float(trainer.model.scale.grad), expected)
                trainer.lr_scheduler.step.assert_called_once()

    def test_train_all_invalid_action_batch_still_has_safe_zero(self):
        method = trainer_method('_train_step')
        for weighting in (False, True):
            trainer = trainer_fixture(weighting)
            batch = [sample(0., valid=False), sample(0., valid=False)]
            trainer._window_normalization = WindowNormalization.from_batches([batch], 7, weighting, 'cpu')
            result = method(trainer, batch)
            self.assertEqual(result['action_loss'], 0.)
            self.assertEqual(result['action_valid_samples'], 0)
            self.assertEqual(float(trainer.model.scale.grad), 0.)

    def test_eval_uses_valid_action_denominator_and_valid_pair_wm_denominator(self):
        method = trainer_method('evaluate')
        trainer = trainer_fixture(True)
        trainer.vla_eval_dataloader = [
            [sample(2., weight=1., wm_loss=2.), sample(0., valid=False, weight=100., wm_valid=False)],
            [sample(8., weight=3., wm_loss=8.), sample(4., weight=2.)],
            [sample(float('nan'), valid=False, wm_valid=False, wm_loss=float('nan'))],
        ]
        result = method(trainer)
        self.assertAlmostEqual(result['eval/action_loss_unweighted'], 14 / 3)
        self.assertAlmostEqual(result['eval/action_loss_sarm_weighted'], 34 / 6)
        self.assertAlmostEqual(result['eval/action_flow_loss_unweighted'], 14 / 3)
        self.assertEqual(result['eval/wm_loss'], 6.)  # (2*1 + 8*2) / 3 valid pairs
        self.assertEqual(result['eval/samples'], 5)
        self.assertEqual(result['eval/action_valid_samples'], 3)
        self.assertEqual(result['eval/wm_valid_pairs'], 3)
        self.assertEqual(trainer.model.reductions, ['none'] * 3)
        self.assertTrue(trainer.model.training)


if __name__ == '__main__':
    unittest.main()
