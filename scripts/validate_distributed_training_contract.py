#!/usr/bin/env python3
"""Tiny opt-in two-rank DeepSpeed test of production window/cursor helpers.

Run on H200 through SSH, e.g. CUDA_VISIBLE_DEVICES=0,1 torchrun
--standalone --nproc_per_node=2 scripts/validate_distributed_training_contract.py
--output-dir /tmp/vjepa-training-contract. No VLA weights/data are loaded.
The temporary checkpoint is removed after assertions; JSON evidence is retained.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from starVLA.training.trainer_utils.window_normalization import WindowNormalization
from starVLA.training.trainer_utils.resumable_data import ResumableDataIterator


class ToyDataset(Dataset):
    def __len__(self):
        return 10  # 3 prepared batches/rank; GA4 necessarily crosses epochs.

    def __getitem__(self, index):
        return {'index': index,
                'x': [(index + 1) / 10, (index % 3 - 1) / 3, (index % 4) / 5],
                'target': (index % 5 - 2) / 4,
                'label': index % 3,
                'action_loss_valid': [index % 3 != 0] * 7,
                'sarm_weight': [0., 0., .01, .05, .2, .4, 1., 2., 4., 7.][index],
                'video_frame_valid': [[index % 4 in (1, 2)] * 4] * 2}


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 3)
        with torch.no_grad():
            self.projection.weight.copy_(torch.arange(9).reshape(3, 3) / 31 - .1)
            self.projection.bias.copy_(torch.tensor([.1, -.2, .3]))

    def forward(self, batch):
        parameter = self.projection.weight
        x = torch.tensor([s['x'] for s in batch], device=parameter.device, dtype=parameter.dtype)
        target = torch.tensor([s['target'] for s in batch], device=parameter.device)
        prediction = self.projection(x).float()
        action = (prediction[:, 0] - target).square()
        wm = (prediction[:, 1] + target).square()
        valid = torch.tensor([all(all(view) for view in s['video_frame_valid']) for s in batch],
                             device=parameter.device)
        return {'action_loss': action,
                'wm_loss': torch.where(valid, wm, 0.).sum() / valid.sum().clamp_min(1),
                'subtask_loss': F.cross_entropy(prediction, torch.tensor(
                    [s['label'] for s in batch], device=parameter.device))}


def reference_loss(model, examples, weighted=True):
    """Independent direct concatenation oracle; no production loss/mask helper."""
    parameter = model.projection.weight
    x = torch.tensor([s['x'] for s in examples], dtype=parameter.dtype, device=parameter.device)
    target = torch.tensor([s['target'] for s in examples], device=parameter.device)
    logits = model.projection(x).float()
    weights = torch.tensor([(s['sarm_weight'] if weighted else 1.) if any(s['action_loss_valid']) else 0.
                            for s in examples], device=parameter.device)
    pair = torch.tensor([all(all(view) for view in s['video_frame_valid']) for s in examples],
                        device=parameter.device)
    return ((logits[:, 0] - target).square() * weights).sum() / weights.sum().clamp_min(1e-6) + (
        (logits[:, 1] + target).square() * pair).sum() / pair.sum().clamp_min(1) + F.cross_entropy(
            logits, torch.tensor([s['label'] for s in examples], device=parameter.device))


def altered(batches, step):
    batches = deepcopy(batches)
    # Exercise an entire zero-action denominator and an entire zero-WM window.
    if step == 2:
        for batch in batches:
            for sample in batch:
                sample['sarm_weight'] = 0.
    if step == 3:
        for batch in batches:
            for sample in batch:
                sample['video_frame_valid'] = [[False] * 4] * 2
    return batches


def flat_parameters(model):
    return torch.cat([p.detach().float().cpu().reshape(-1) for p in model.parameters()])


def rng_probe(device):
    return {'python': random.random(), 'numpy': float(np.random.rand()),
            'torch': torch.rand(3).tolist(), 'cuda': torch.rand(3, device=device).cpu().tolist()}


def main():
    from accelerate import Accelerator, DeepSpeedPlugin, DataLoaderConfiguration
    from accelerate.utils import GradientAccumulationPlugin
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plugin = DeepSpeedPlugin(hf_ds_config={
        'train_micro_batch_size_per_gpu': 2,
        'gradient_accumulation_steps': 4,
        'train_batch_size': 16,
        'gradient_clipping': 0.,
        'zero_optimization': {'stage': 2},
        'zero_allow_untested_optimizer': True,
        'fp16': {'enabled': False}, 'bf16': {'enabled': False},
        'steps_per_print': 100000,
    })
    accelerator = Accelerator(
        deepspeed_plugin=plugin,
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=4, sync_with_dataloader=False),
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=42),
    )
    if accelerator.num_processes != 2 or accelerator.device.type != 'cuda':
        raise RuntimeError('This validation requires exactly two CUDA ranks on the GPU server')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    torch.manual_seed(913 + accelerator.process_index)
    random.seed(111 + accelerator.process_index)
    np.random.seed(211 + accelerator.process_index)
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    loader = DataLoader(ToyDataset(), batch_size=2, shuffle=True, collate_fn=lambda batch: batch)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    reference = ToyModel()
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=.01, momentum=.9)

    def new_cursor():
        return ResumableDataIterator(loader, world_size=2, gradient_accumulation_steps=4,
                                     per_device_batch_size=2, data_seed=42)

    cursor = new_cursor()
    report = {'ok': False, 'rank': accelerator.process_index, 'world_size': 2,
              'gradient_accumulation_steps': 4, 'prepared_batches_per_epoch': len(loader),
              'precision': 'fp32', 'zero_stage': 2, 'windows': []}
    checkpoint = args.output_dir / 'temporary_checkpoint'

    def update(batches, step, compare_reference=True):
        batches = altered(batches, step)
        gathered = [None, None]
        dist.all_gather_object(gathered, batches)
        all_examples = [s for rank_batches in gathered for batch in rank_batches for s in batch]
        normalization = WindowNormalization.from_batches(batches, 7, True, accelerator.device)
        before = flat_parameters(accelerator.unwrap_model(model))
        reference_before = flat_parameters(reference)
        if compare_reference:
            reference_optimizer.zero_grad()
            ref_loss = reference_loss(reference, all_examples)
            ref_loss.backward()
            reference_grad = torch.cat([p.grad.detach().reshape(-1) for p in reference.parameters()])
            reference_optimizer.step()
        flags, param_changes = [], []
        previous = before.clone()
        for batch in batches:
            with accelerator.accumulate(model):
                output = model(batch)
                losses = normalization.losses(output, batch)
                accelerator.backward(sum(losses.values()))
                optimizer.step()
                optimizer.zero_grad()
                flags.append(bool(accelerator.sync_gradients))
                current = flat_parameters(accelerator.unwrap_model(model))
                param_changes.append(float((current - previous).abs().max()))
                previous = current
        after = flat_parameters(accelerator.unwrap_model(model))
        assert flags == [False, False, False, True], flags
        assert param_changes[:3] == [0., 0., 0.], param_changes
        row = {'step': step, 'indices': [[s['index'] for s in b] for b in batches],
               'sync_flags': flags, 'parameter_changes_per_microbatch': param_changes,
               'global_denominators': normalization.denominators.cpu().tolist(),
               'cursor': cursor.state_dict()}
        if compare_reference:
            expected = flat_parameters(reference)
            error = float((after - expected).abs().max())
            assert error < 3e-6, (step, error, after.tolist(), expected.tolist())
            row['reference_parameter_max_abs_error'] = error
            row['reference_gradient_norm'] = float(reference_grad.norm())
            # First momentum step gives a direct effective-gradient measurement.
            if step == 1:
                effective = (before - after) / .01
                grad_error = float((effective - reference_grad).abs().max())
                assert grad_error < 5e-5, grad_error
                row['effective_gradient_max_abs_error'] = grad_error
        return row, after

    try:
        for step in (1, 2):
            batches = [next(cursor) for _ in range(4)]
            row, _ = update(batches, step)
            report['windows'].append(row)
        saved_cursor = cursor.state_dict()
        accelerator.save_state(str(checkpoint), safe_serialization=False)
        if accelerator.is_main_process:
            (checkpoint / 'cursor.json').write_text(json.dumps(saved_cursor))
        accelerator.wait_for_everyone()
        expected_probe = rng_probe(accelerator.device)
        expected_batches = [next(cursor) for _ in range(4)]
        expected_row, expected_parameters = update(expected_batches, 3)
        expected_cursor = cursor.state_dict()
        report['windows'].append(expected_row)
        accelerator.load_state(str(checkpoint))
        cursor = new_cursor()
        cursor.load_state_dict(json.loads((checkpoint / 'cursor.json').read_text()))
        actual_probe = rng_probe(accelerator.device)
        actual_batches = [next(cursor) for _ in range(4)]
        actual_row, actual_parameters = update(actual_batches, 3, compare_reference=False)
        assert actual_probe == expected_probe, (actual_probe, expected_probe)
        assert actual_batches == expected_batches
        assert cursor.state_dict() == expected_cursor
        resume_error = float((actual_parameters - expected_parameters).abs().max())
        assert resume_error < 1e-7, resume_error
        report.update(ok=True, resume={'rng_exact': True, 'next_window_exact': True,
                                      'cursor_exact': True, 'parameters_max_abs_error': resume_error,
                                      'saved_cursor': saved_cursor})
    finally:
        (args.output_dir / f'rank{accelerator.process_index}.json').write_text(json.dumps(report, indent=2))
        accelerator.wait_for_everyone()
        if accelerator.is_main_process and checkpoint.exists():
            shutil.rmtree(checkpoint)
        accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == '__main__':
    main()
