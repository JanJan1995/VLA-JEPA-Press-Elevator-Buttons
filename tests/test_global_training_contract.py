"""Independent concatenation oracle for production GA-window loss normalization."""
from copy import deepcopy
import unittest

import torch
from scripts.validate_distributed_training_contract import ToyDataset, ToyModel, reference_loss
from starVLA.training.trainer_utils.window_normalization import WindowNormalization


class GlobalWindowNormalizationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def compare(self, weighted=True, zero_action=False, zero_wm=False):
        dataset = ToyDataset()
        batches = [[dataset[i] for i in ids] for ids in ([0, 1], [2], [3, 4, 5], [6, 7, 8, 9])]
        if zero_action:
            for batch in batches:
                for item in batch:
                    item['sarm_weight'] = 0.
                    item['action_loss_valid'] = [False] * 7
        if zero_wm:
            for batch in batches:
                for item in batch:
                    item['video_frame_valid'] = [[False] * 4] * 2
        model, reference = ToyModel(), ToyModel()
        normalization = WindowNormalization.from_batches(batches, 7, weighted, torch.device('cpu'))
        normalized_value = 0.
        for batch in batches:
            loss = sum(normalization.losses(model(batch), batch).values()) / 4
            normalized_value += float(loss.detach())
            loss.backward()
        expected = reference_loss(reference, [item for batch in batches for item in batch], weighted)
        expected.backward()
        self.assertAlmostEqual(normalized_value, float(expected.detach()), places=6)
        for actual, target in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, target.grad, atol=2e-7, rtol=2e-6)
        if zero_action:
            self.assertEqual(float(normalization.denominators[0]), 0.)
        if zero_wm:
            self.assertEqual(float(normalization.denominators[1]), 0.)

    def test_unequal_weight_and_valid_pair_counts_match_global_gradient(self):
        self.compare()

    def test_unweighted_objective_matches_global_valid_sample_gradient(self):
        self.compare(weighted=False)

    def test_zero_global_action_or_wm_denominators_are_finite(self):
        for action, wm in ((True, False), (False, True), (True, True)):
            with self.subTest(action=action, wm=wm):
                self.compare(zero_action=action, zero_wm=wm)

    def test_old_mean_of_microbatch_means_disagrees_on_imbalanced_data(self):
        dataset = ToyDataset()
        batches = [[dataset[i] for i in ids] for ids in ([0, 1], [2], [3, 4, 5], [6, 7, 8, 9])]
        model, reference = ToyModel(), ToyModel()
        old = sum(reference_loss(model, batch) for batch in batches) / len(batches)
        old.backward()
        reference_loss(reference, [item for batch in batches for item in batch]).backward()
        error = max(float((actual.grad - target.grad).abs().max()) for actual, target in zip(model.parameters(), reference.parameters()))
        self.assertGreater(error, .01)

    def test_nonfinite_negative_weights_and_empty_window_rejected(self):
        for weight in (float('nan'), float('inf'), -.1):
            item = deepcopy(ToyDataset()[1])
            item['sarm_weight'] = weight
            with self.assertRaises(ValueError):
                WindowNormalization.from_batches([[item]], 7, True, torch.device('cpu'))
        with self.assertRaises(ValueError):
            WindowNormalization.from_batches([], 7, True, torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
