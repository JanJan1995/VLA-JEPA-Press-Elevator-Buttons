"""Real Accelerate prepared CPU loaders: data cursor and model RNG recovery."""
from copy import deepcopy
import random
import unittest

import numpy as np
import torch
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader, Dataset

from starVLA.training.trainer_utils.resumable_data import ResumableDataIterator, preserve_model_rng


class DeterministicDataset(Dataset):
    def __init__(self, size):
        self.size = size
    def __len__(self):
        return self.size
    def __getitem__(self, index):
        return index


def make_stream(size=65, rank=0, workers=0, **changes):
    torch.manual_seed(800 + rank)
    loader = prepare_data_loader(
        DataLoader(DeterministicDataset(size), batch_size=4, shuffle=True, num_workers=workers),
        num_processes=2, process_index=rank, put_on_device=False,
        use_seedable_sampler=True, data_seed=42,
    )
    contract = dict(world_size=2, gradient_accumulation_steps=4, per_device_batch_size=4, data_seed=42)
    contract.update(changes)
    return ResumableDataIterator(loader, **contract)


def rng_snapshot():
    return random.getstate(), deepcopy(np.random.get_state()), torch.get_rng_state().clone()


def restore_rng(snapshot):
    random.setstate(snapshot[0]); np.random.set_state(snapshot[1]); torch.set_rng_state(snapshot[2])


class ResumableDataTest(unittest.TestCase):
    def assert_rng_equal(self, before):
        after = rng_snapshot()
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[1][0], after[1][0])
        np.testing.assert_array_equal(before[1][1], after[1][1])
        self.assertEqual(before[1][2:], after[1][2:])
        self.assertTrue(torch.equal(before[2], after[2]))

    def test_mid_epoch_and_boundary_resume_two_ranks(self):
        for rank in (0, 1):
            for consumed in (0, 3, 9, 10, 20):
                with self.subTest(rank=rank, consumed=consumed):
                    uninterrupted = make_stream(rank=rank)
                    for _ in range(consumed): next(uninterrupted)
                    saved = uninterrupted.state_dict()
                    expected = [next(uninterrupted).tolist() for _ in range(15)]
                    restored = make_stream(rank=rank)
                    restored.load_state_dict(saved)
                    actual = [next(restored).tolist() for _ in range(15)]
                    self.assertEqual(actual, expected)
                    self.assertEqual(restored.state_dict(), uninterrupted.state_dict())

    def test_iterator_and_all_next_calls_preserve_model_rng(self):
        stream = make_stream()
        random.seed(234); np.random.seed(234); torch.manual_seed(234)
        before = rng_snapshot()
        stream.initialize()
        self.assert_rng_equal(before)
        for _ in range(20):
            next(stream)
            self.assert_rng_equal(before)

    def test_dataset_workers_do_not_change_resume_sequence(self):
        stream = make_stream(workers=2)
        for _ in range(5): next(stream)
        state = stream.state_dict()
        expected = [next(stream).tolist() for _ in range(8)]
        restored = make_stream(workers=2)
        restored.load_state_dict(state)
        actual = [next(restored).tolist() for _ in range(8)]
        self.assertEqual(actual, expected)

    def test_restored_model_random_draws_match_uninterrupted(self):
        stream = make_stream()
        for _ in range(5): next(stream)
        random.seed(89); np.random.seed(89); torch.manual_seed(89)
        state, model_rng = stream.state_dict(), rng_snapshot()
        expected = []
        for _ in range(12):
            expected.append((next(stream).tolist(), random.random(), float(np.random.random()), torch.rand(3).tolist()))
        restored = make_stream()
        restored.load_state_dict(state)
        restore_rng(model_rng)
        actual = []
        for _ in range(12):
            actual.append((next(restored).tolist(), random.random(), float(np.random.random()), torch.rand(3).tolist()))
        self.assertEqual(actual, expected)

    def test_contract_mismatches_rejected_without_state_mutation(self):
        stream = make_stream()
        for _ in range(3): next(stream)
        state = stream.state_dict()
        for name in state['contract']:
            changed = deepcopy(state)
            changed['contract'][name] += 1
            restored = make_stream()
            pristine = restored.state_dict()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'mismatch'):
                restored.load_state_dict(changed)
            self.assertEqual(restored.state_dict(), pristine)

    def test_missing_legacy_and_corrupt_cursor_fail_closed(self):
        good = make_stream().state_dict()
        invalid = [None, {}, {'steps':20}, {**good, 'schema_version':999}, {**good, 'schema_version':True},
                   {**good, 'epoch':-1}, {**good, 'batches_consumed_in_epoch':10},
                   {**good, 'total_batches_consumed':1}, {**good, 'epoch':True}]
        for state in invalid:
            with self.subTest(state=state), self.assertRaises(ValueError):
                make_stream().load_state_dict(state)

    def test_restore_after_initialize_rejected(self):
        stream = make_stream()
        state = stream.state_dict()
        stream.initialize()
        with self.assertRaises(RuntimeError): stream.load_state_dict(state)

    def test_raw_unseeded_or_stochastic_contract_rejected(self):
        raw = DataLoader(DeterministicDataset(16), batch_size=4, shuffle=True)
        contract = dict(world_size=2, gradient_accumulation_steps=4, per_device_batch_size=4, data_seed=42)
        with self.assertRaisesRegex(ValueError, 'prepared'): ResumableDataIterator(raw, **contract)
        unseeded = prepare_data_loader(raw, num_processes=2, process_index=0, put_on_device=False)
        with self.assertRaisesRegex(ValueError, 'Seedable'): ResumableDataIterator(unseeded, **contract)
        with self.assertRaisesRegex(ValueError, 'deterministic'): make_stream(deterministic_dataset=False)
        with self.assertRaisesRegex(ValueError, 'seed'): make_stream(data_seed=7)
        with self.assertRaisesRegex(ValueError, 'world_size'): make_stream(world_size=1)
        with self.assertRaisesRegex(ValueError, 'batch size'): make_stream(per_device_batch_size=8)

    def test_rng_restored_when_operation_raises(self):
        before = rng_snapshot()
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            with preserve_model_rng():
                torch.rand(4); np.random.random(); random.random()
                raise RuntimeError('failure')
        self.assert_rng_equal(before)


if __name__ == '__main__':
    unittest.main()
