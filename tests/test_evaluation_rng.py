"""Production evaluation reproducibility, RNG isolation and exceptional cleanup."""
from copy import deepcopy
import random
import unittest

import numpy as np
import torch
from torch import nn
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader

from starVLA.training.trainer_utils.evaluation_rng import isolated_evaluation
from test_loss_aggregation import trainer_fixture, trainer_method, sample


def snapshot():
    return random.getstate(), deepcopy(np.random.get_state()), torch.get_rng_state().clone()


class StochasticEvalModel(nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.frozen = nn.Linear(1, 1)
        self.frozen.eval()
        self.fail = fail
        self.seen = []
    def forward(self, batch, **kwargs):
        if self.training:
            raise AssertionError('Evaluation ran in training mode')
        self.seen.extend(x['test_loss'] for x in batch)
        noise = torch.rand(len(batch)) + random.random() + float(np.random.random())
        if self.fail:
            raise RuntimeError('synthetic eval failure')
        values = noise + torch.tensor([x['test_loss'] for x in batch])
        return {'action_loss':values, 'wm_loss':noise.mean()}


class EvaluationRNGTest(unittest.TestCase):
    def assert_rng_equal(self, before):
        after = snapshot()
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[1][0], after[1][0])
        np.testing.assert_array_equal(before[1][1], after[1][1])
        self.assertEqual(before[1][2:], after[1][2:])
        self.assertTrue(torch.equal(before[2], after[2]))

    def fixture(self, fail=False):
        trainer = trainer_fixture(False)
        trainer.model = StochasticEvalModel(fail)
        trainer.config.seed = 42
        trainer.vla_eval_dataloader = prepare_data_loader(
            DataLoader([sample(float(i)) for i in range(8)],batch_size=2,shuffle=True,collate_fn=list),
            num_processes=1,process_index=0,use_seedable_sampler=True,data_seed=42,put_on_device=False,
        )
        trainer.vla_eval_dataloader.set_epoch(7)
        return trainer

    def test_real_evaluate_repeats_order_and_losses_without_advancing_training_rng(self):
        trainer = self.fixture()
        evaluate = trainer_method('evaluate')
        random.seed(17); np.random.seed(17); torch.manual_seed(17)
        before = snapshot()
        first = evaluate(trainer)
        self.assert_rng_equal(before)
        first_order = list(trainer.model.seen)
        self.assertTrue(trainer.model.training)
        self.assertFalse(trainer.model.frozen.training)
        random.random(); np.random.random(); torch.rand(10)
        trainer.model.seen.clear()
        before = snapshot()
        second = evaluate(trainer)
        self.assert_rng_equal(before)
        self.assertEqual(first, second)
        self.assertEqual(first_order, trainer.model.seen)

    def test_rank_seed_and_explicit_eval_seed_are_honored(self):
        trainer = self.fixture();evaluate = trainer_method('evaluate')
        baseline = evaluate(trainer)
        trainer.config.trainer.eval_seed = 100042
        self.assertEqual(baseline,evaluate(trainer))
        trainer.accelerator.process_index = 1
        self.assertNotEqual(baseline['eval/action_loss_unweighted'],evaluate(trainer)['eval/action_loss_unweighted'])
        trainer.accelerator.process_index = 0
        trainer.config.trainer.eval_seed = 6
        self.assertNotEqual(baseline['eval/action_loss_unweighted'],evaluate(trainer)['eval/action_loss_unweighted'])

    def test_actual_forward_failure_restores_rng_and_each_module_mode(self):
        trainer = self.fixture(fail=True)
        before = snapshot()
        with self.assertRaisesRegex(RuntimeError,'synthetic eval failure'):
            trainer_method('evaluate')(trainer)
        self.assert_rng_equal(before)
        self.assertTrue(trainer.model.training)
        self.assertFalse(trainer.model.frozen.training)

    def test_initial_eval_mode_remains_eval_after_success(self):
        trainer = self.fixture();trainer.model.eval()
        trainer_method('evaluate')(trainer)
        self.assertTrue(all(not module.training for module in trainer.model.modules()))

    def test_helper_restores_after_loader_reset_failure(self):
        class BrokenLoader:
            def set_epoch(self, epoch):
                random.random();np.random.random();torch.rand(1)
                raise RuntimeError('loader reset failure')
        model = StochasticEvalModel()
        before=snapshot()
        with self.assertRaisesRegex(RuntimeError,'loader reset failure'):
            with isolated_evaluation(model,BrokenLoader(),42):
                self.fail('Unreachable')
        self.assert_rng_equal(before)
        self.assertTrue(model.training)
        self.assertFalse(model.frozen.training)


if __name__ == '__main__':unittest.main()
