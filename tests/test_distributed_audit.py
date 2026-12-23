"""Actual Accelerate CPU sharding and read-only diagnostic contracts."""
import json
import random
import unittest

import numpy as np
import torch
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler, Sampler

from starVLA.training.trainer_utils.distributed_audit import forecast_sampler, summarize_rank_indices


class IndexOnlyDataset(Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        raise AssertionError("Forecast must not decode dataset items")

    def __deepcopy__(self, memo):
        raise AssertionError("Forecast must not copy the dataset")


class RandomConsumingSampler(Sampler):
    def __init__(self, dataset, fail=False):
        self.dataset = dataset
        self.generator = torch.Generator().manual_seed(91)
        self.calls = 0
        self.fail = fail

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        self.calls += 1
        torch.rand(1)
        np.random.random()
        random.random()
        if self.fail:
            raise RuntimeError("diagnostic fixture failure")
        yield from torch.randperm(len(self.dataset), generator=self.generator).tolist()


def rng_snapshot():
    return torch.get_rng_state().clone(), np.random.get_state(), random.getstate()


class DistributedAuditTest(unittest.TestCase):
    def assert_rng_equal(self, before):
        after = rng_snapshot()
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertEqual(before[1][0], after[1][0])
        np.testing.assert_array_equal(before[1][1], after[1][1])
        self.assertEqual(before[1][2:], after[1][2:])
        self.assertEqual(before[2], after[2])

    def forecasts(self, size, double_shard):
        results = []
        for rank in range(2):
            dataset = IndexOnlyDataset(size)
            sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, shuffle=False) if double_shard else None
            loader = prepare_data_loader(
                DataLoader(dataset, batch_size=8, sampler=sampler),
                num_processes=2, process_index=rank, dispatch_batches=False,
                put_on_device=False,
            )
            before = rng_snapshot()
            forecast = forecast_sampler(loader)
            self.assert_rng_equal(before)
            self.assertTrue(forecast["rng_unchanged"])
            self.assertEqual(forecast["prepared_batches"], len(loader))
            results.append(forecast)
        return results

    def test_actual_accelerate_double_and_single_sharding(self):
        for size, double_shard, total, unique in (
            (64, True, 32, 32), (64, False, 64, 64),
            (65, True, 48, 34), (65, False, 80, 65),
        ):
            with self.subTest(size=size, double_shard=double_shard):
                forecasts = self.forecasts(size, double_shard)
                summary = summarize_rank_indices(forecasts)
                self.assertEqual(summary["total_processed"], total)
                self.assertEqual(summary["unique"], unique)
                self.assertEqual(summary["missing"], size - unique)
                self.assertEqual(summary["duplicates"], total - unique)
                self.assertAlmostEqual(summary["coverage"], unique / size)
                self.assertNotIn('"indices"', json.dumps(summary))
                types = [node["type"].rsplit(".", 1)[-1] for node in forecasts[0]["sampler_chain"]]
                self.assertEqual(types[:2], ["BatchSamplerShard", "BatchSampler"])
                self.assertEqual(types[-1], "DistributedSampler" if double_shard else "SequentialSampler")
                if double_shard:
                    self.assertEqual(forecasts[1]["sampler_chain"][-1]["rank"], 1)
                    self.assertEqual(forecasts[0]["sampler_chain"][-1]["seed"], 0)

    def test_forecast_restores_rng_and_preserves_sampler_owned_state(self):
        dataset = IndexOnlyDataset(9)
        sampler = RandomConsumingSampler(dataset)
        loader = DataLoader(dataset, batch_sampler=BatchSampler(sampler, 4, False))
        before = rng_snapshot()
        generator_before = sampler.generator.get_state().clone()
        first = forecast_sampler(loader)
        second = forecast_sampler(loader)
        self.assertEqual(first["indices"], second["indices"])
        self.assertEqual(sampler.calls, 0)
        self.assertTrue(torch.equal(generator_before, sampler.generator.get_state()))
        self.assert_rng_equal(before)

    def test_forecast_restores_rng_when_iteration_raises(self):
        dataset = IndexOnlyDataset(9)
        sampler = RandomConsumingSampler(dataset, fail=True)
        loader = DataLoader(dataset, batch_size=4, sampler=sampler)
        before = rng_snapshot()
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            forecast_sampler(loader)
        self.assert_rng_equal(before)
        self.assertEqual(sampler.calls, 0)

    def test_next_loader_epoch_is_used_only_on_the_copy(self):
        dataset = IndexOnlyDataset(64)
        sampler = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True)
        loader = prepare_data_loader(DataLoader(dataset, batch_size=8, sampler=sampler),
                                   num_processes=2, process_index=0, dispatch_batches=False)
        first = forecast_sampler(loader)
        loader.iteration = 3
        later = forecast_sampler(loader)
        self.assertNotEqual(first["indices"], later["indices"])
        self.assertEqual(later["sampler_chain"][-1]["epoch"], 3)
        self.assertEqual(later["epoch"], 3)
        self.assertEqual(sampler.epoch, 0)
        self.assertEqual(loader.iteration, 3)

    def test_summary_distinguishes_pairwise_and_all_rank_overlap(self):
        def item(indices):
            return {"dataset_size": 5, "indices": indices, "prepared_batches": 1, "rng_unchanged": True}
        summary = summarize_rank_indices([item([0, 0, 1]), item([1, 2]), item([2, 3])])
        self.assertEqual(summary["unique"], 4)
        self.assertEqual(summary["duplicates"], 3)
        self.assertEqual(summary["intersection"], 0)
        self.assertEqual(summary["cross_rank_duplicates"], 2)
        self.assertEqual([pair["count"] for pair in summary["pairwise_intersections"]], [1, 0, 1])

    def test_summary_rejects_inconsistent_datasets_and_bad_indices(self):
        valid = {"dataset_size": 2, "indices": [0], "prepared_batches": 1, "rng_unchanged": True}
        for invalid in ({**valid, "dataset_size": 3}, {**valid, "indices": [2]}):
            with self.assertRaises(ValueError):
                summarize_rank_indices([valid, invalid])
        with self.assertRaises(ValueError):
            summarize_rank_indices([])


if __name__ == "__main__":
    unittest.main()
