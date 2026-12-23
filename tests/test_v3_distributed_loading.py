"""Real v3 factories + CPU Gloo ranks + Accelerate, without video/GPU access.

Run: CUDA_VISIBLE_DEVICES='' python -m unittest tests.test_v3_distributed_loading -v
Only the expensive dataset construction functions are mocked. All samplers,
collation, DataLoaders, process-group queries and Accelerate wrappers are real.
"""
from datetime import timedelta
import json
import multiprocessing
import os
from pathlib import Path
import random
import tempfile
import traceback
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from accelerate.data_loader import prepare_data_loader
from omegaconf import OmegaConf

from starVLA.dataloader import build_dataloader, build_train_eval_dataloaders
from starVLA.training.trainer_utils.distributed_audit import forecast_sampler


class IndexDataset(Dataset):
    dataset_statistics = {}
    sample_weighting_statistics = None

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return {'index': int(index)}


def _observe(loader):
    prediction = forecast_sampler(loader)
    actual = [sample['index'] for batch in loader for sample in batch]
    return {'forecast': prediction, 'actual': actual}


def _rank_worker(rank, root):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_num_threads(1)
    root = Path(root)
    try:
        dist.init_process_group('gloo', init_method=f'file://{root}/rendezvous',
                                rank=rank, world_size=2, timeout=timedelta(seconds=90))
        records = {}
        for factory in ('paired', 'single'):
            for size in (64, 65):
                # Same data_seed must override intentionally different process RNGs.
                torch.random.default_generator.manual_seed(5100 + rank * 37)
                np.random.seed(6100 + rank * 37)
                random.seed(7100 + rank * 37)
                cfg = OmegaConf.create({
                    'output_dir': str(root / f'{factory}_{size}'), 'seed': 42,
                    'datasets': {'vla_data': {'dataset_py': 'lerobot_v3_datasets',
                        'per_device_batch_size': 8, 'num_workers': 0,
                        'eval_ratio': .1, 'split_seed': 42}},
                    'framework': {'action_model': {'action_horizon': 7},
                                  'vj2_model': {'num_frames': 4}},
                    'trainer': {},
                })
                dataset = IndexDataset(size)
                if factory == 'paired':
                    with patch('starVLA.dataloader.lerobot_v3_datasets.get_lerobot_v3_train_eval_datasets',
                               return_value=(dataset, IndexDataset(size), {'test': True})):
                        train, evaluation = build_train_eval_dataloaders(cfg)
                else:
                    with patch('starVLA.dataloader.lerobot_v3_datasets.get_lerobot_v3_datasets',
                               return_value=dataset):
                        train = build_dataloader(cfg, dataset_py='lerobot_v3_datasets')
                    evaluation = None
                record = {'raw_train_sampler': type(train.sampler).__name__}

                def prepare(loader):
                    return prepare_data_loader(
                        loader, device=torch.device('cpu'), num_processes=2,
                        process_index=rank, put_on_device=False, dispatch_batches=False,
                        use_seedable_sampler=True, data_seed=42,
                    )

                train = prepare(train)
                record['train_epochs'] = [_observe(train), _observe(train)]
                if evaluation is not None:
                    record['raw_eval_sampler'] = type(evaluation.sampler).__name__
                    record['eval'] = _observe(prepare(evaluation))
                records[f'{factory}_{size}'] = record
        (root / f'rank{rank}.json').write_text(json.dumps(records))
    except Exception:
        (root / f'rank{rank}.error').write_text(traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class V3DistributedLoadingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        context = multiprocessing.get_context('spawn')
        processes = [context.Process(target=_rank_worker, args=(rank, str(root))) for rank in (0, 1)]
        for process in processes:
            process.start()
        try:
            for process in processes:
                process.join(timeout=120)
            errors = [path.read_text() for path in root.glob('*.error')]
            if errors or any(process.exitcode != 0 for process in processes):
                raise AssertionError('CPU rank workers failed: ' + '\n'.join(errors)
                                     + f' exitcodes={[p.exitcode for p in processes]}')
            cls.ranks = [json.loads((root / f'rank{rank}.json').read_text()) for rank in (0, 1)]
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

    def test_both_factories_never_install_a_second_distributed_sampler(self):
        for rank in self.ranks:
            for name, record in rank.items():
                with self.subTest(name=name):
                    self.assertEqual(record['raw_train_sampler'], 'RandomSampler')
                    if name.startswith('paired'):
                        self.assertEqual(record['raw_eval_sampler'], 'SequentialSampler')
                    chain = record['train_epochs'][0]['forecast']['sampler_chain']
                    types = [node['type'].rsplit('.', 1)[-1] for node in chain]
                    self.assertIn('SeedableRandomSampler', types)
                    self.assertNotIn('DistributedSampler', types)

    def test_two_ranks_cover_every_index_despite_different_global_rng(self):
        for factory in ('paired', 'single'):
            for size in (64, 65):
                for epoch in (0, 1):
                    with self.subTest(factory=factory, size=size, epoch=epoch):
                        rows = [r[f'{factory}_{size}']['train_epochs'][epoch]['actual'] for r in self.ranks]
                        flat = rows[0] + rows[1]
                        self.assertEqual(set(flat), set(range(size)))
                        if size == 64:
                            self.assertEqual(len(flat), 64)
                            self.assertFalse(set(rows[0]) & set(rows[1]))
                        else:
                            # even_batches fills the last 16-sample global batch.
                            self.assertEqual(len(flat), 80)
                            self.assertEqual(len(flat) - len(set(flat)), 15)
                            self.assertEqual([len(row) for row in rows], [40, 40])

    def test_epochs_shuffle_differently_and_factory_orders_agree(self):
        for rank in self.ranks:
            for size in (64, 65):
                paired = rank[f'paired_{size}']['train_epochs']
                single = rank[f'single_{size}']['train_epochs']
                self.assertNotEqual(paired[0]['actual'], paired[1]['actual'])
                self.assertEqual([e['actual'] for e in paired], [e['actual'] for e in single])
                self.assertEqual([e['forecast']['epoch'] for e in paired], [0, 1])

    def test_forecasts_equal_real_iterator_and_do_not_change_rng(self):
        for rank in self.ranks:
            for record in rank.values():
                observations = record['train_epochs'] + ([record['eval']] if 'eval' in record else [])
                for observation in observations:
                    self.assertTrue(observation['forecast']['rng_unchanged'])
                    self.assertEqual(observation['forecast']['indices'], observation['actual'])
                    self.assertEqual(observation['forecast']['indices'][:16], observation['actual'][:16])

    def test_eval_global_batch_order_covers_dataset_with_only_tail_padding(self):
        for size in (64, 65):
            ranks = [r[f'paired_{size}']['eval']['actual'] for r in self.ranks]
            restored = []
            for offset in range(0, len(ranks[0]), 8):
                for rank in ranks:
                    restored.extend(rank[offset:offset + 8])
            self.assertEqual(restored[:size], list(range(size)))
            self.assertEqual(set(restored), set(range(size)))
            self.assertEqual(restored[size:], [] if size == 64 else list(range(15)))


if __name__ == '__main__':
    unittest.main()
