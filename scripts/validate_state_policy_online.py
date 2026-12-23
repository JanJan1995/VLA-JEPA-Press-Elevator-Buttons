#!/usr/bin/env python3
"""Opt-in real-data state-head / online 384 validation on a GPU server.

Loads the exact new architecture and a strict full checkpoint, including a
DeepSpeed steps_N/pytorch_model/mp_rank_00_model_states.pt['module'] payload.
Runs B1/B8 policy inference, state perturbation, shared-encoder gradients,
and synchronized latency measurements. Does not train or save a model.
"""
import argparse
import bisect
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from starVLA.model.framework import build_framework
from starVLA.dataloader.lerobot_v3_datasets import get_lerobot_v3_train_eval_datasets
from starVLA.training.trainer_utils.provenance import verify_encoder_provenance, assert_resume_identity
from starVLA.model.modules.image_geometry import transform_pil_image


def checkpoint_payload(path):
    path = Path(path)
    if path.is_dir():
        candidates = [path / 'pytorch_model/mp_rank_00_model_states.pt', path / 'mp_rank_00_model_states.pt']
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError('No DeepSpeed model state found in checkpoint directory')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if isinstance(state, dict) and 'module' in state:
        state = state['module']
    if not isinstance(state, dict):
        raise TypeError('Expected flat model state_dict or DeepSpeed module state_dict')
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batches', type=int, nargs='+', default=[1, 8])
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if min(args.batches) < 1 or args.warmup < 0 or args.iterations < 1:
        parser.error('Positive batch/iteration counts and nonnegative warmup required')
    report = {'ok': False, 'config': str(args.config), 'checkpoint': str(args.checkpoint),
              'device': args.device, 'online': [], 'latency_scope': 'predict_action including source-image geometry, Qwen processor/model, DiT and readout; excludes camera acquisition, network, robot execution and source decoding'}
    try:
        if not args.device.startswith('cuda'):
            raise ValueError('This full-model benchmark requires an explicitly selected CUDA device')
        torch.cuda.set_device(args.device)
        torch.set_num_threads(4)
        cfg = OmegaConf.load(args.config)
        identity = verify_encoder_provenance(cfg)
        if args.checkpoint.is_dir():
            assert_resume_identity(args.checkpoint, identity)
        torch.manual_seed(int(cfg.get('seed', 42)))
        model = build_framework(cfg)
        loaded = model.load_state_dict(checkpoint_payload(args.checkpoint), strict=True)
        assert not loaded.missing_keys and not loaded.unexpected_keys
        model.to(device=args.device, dtype=torch.bfloat16).eval()
        if not model.subtask_use_state:
            raise ValueError('Benchmark requires subtask.use_state=true')
        data_cfg = cfg.datasets.vla_data
        train, _, _ = get_lerobot_v3_train_eval_datasets(
            data_cfg=data_cfg, action_horizon=cfg.framework.action_model.action_horizon,
            video_horizon=cfg.framework.vj2_model.num_frames, eval_ratio=float(data_cfg.eval_ratio),
            split_seed=int(data_cfg.get('split_seed', cfg.get('seed', 42))),
            sample_weighting_cfg=cfg.trainer.get('sample_weighting', None),
        )
        samples = [train[index] for index in range(max(args.batches))]
        raw_images = []
        for index, sample in enumerate(samples):
            dataset_index = bisect.bisect_right(train.cumulative_sizes, index)
            previous = train.cumulative_sizes[dataset_index - 1] if dataset_index else 0
            dataset = train.datasets[dataset_index]
            raw = dataset.dataset[int(dataset.indices[index - previous])]
            views = []
            for view_index, key in enumerate(dataset.image_keys):
                frame = raw[key][0]
                if frame.dtype != torch.uint8:
                    frame = (frame.float() * 255).clamp(0, 255).round().to(torch.uint8)
                image = Image.fromarray(frame.permute(1, 2, 0).cpu().numpy())
                prepared = transform_pil_image(image, int(data_cfg.resolution_size), data_cfg.image_geometry_policy)
                np.testing.assert_array_equal(np.asarray(prepared), np.asarray(sample['image'][view_index]))
                np.testing.assert_array_equal(np.asarray(prepared), sample['video'][view_index, 0])
                views.append(image)
            raw_images.append(views)
        report['input_source'] = 'real decoded source PIL frames; geometry runs inside timed predict_action'
        report['source_image_sizes'] = [[list(image.size) for image in views] for views in raw_images]
        report['dataset_current_video_inference_pixels_identical'] = True
        stats = next(iter(train.dataset_statistics.values()))['action']
        model.configure_action_normalization_stats(stats)
        linear_shapes = [[layer.in_features, layer.out_features] for layer in model.subtask_head.modules() if isinstance(layer, torch.nn.Linear)]
        assert linear_shapes == [[2816, 512], [512, 3]], linear_shapes
        encoder_names = [name for name, parameter in model.named_parameters(remove_duplicate=False)
                         if any(parameter is shared for shared in model.action_model.state_encoder.parameters())]
        assert encoder_names and all(name.startswith('action_model.state_encoder.') for name in encoder_names)
        assert len(encoder_names) == len(list(model.action_model.state_encoder.parameters()))
        report.update(head_linear_shapes=linear_shapes, shared_state_parameter_names=encoder_names)

        # Only the shared state encoder needs gradients for this routing check.
        model.requires_grad_(False)
        model.action_model.state_encoder.requires_grad_(True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model([samples[0]], return_subtask_logits=True)
        gradients = torch.autograd.grad(output['subtask_loss'], tuple(model.action_model.state_encoder.parameters()))
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        norm = float(torch.stack([gradient.float().norm() ** 2 for gradient in gradients]).sum().sqrt())
        assert norm > 0, 'Subtask loss is disconnected from shared state encoder'
        report['subtask_shared_encoder_gradient_norm'] = norm
        del output, gradients
        model.requires_grad_(False)

        for batch_size in args.batches:
            examples = samples[:batch_size]
            images = raw_images[:batch_size]
            instructions = [sample['lang'] for sample in examples]
            state = np.stack([sample['state'] for sample in examples])
            encoder_calls, grids = [], []
            hook = model.action_model.state_encoder.register_forward_pre_hook(lambda module, inputs: encoder_calls.append(inputs[0].shape[0]))
            original_build = model.qwen_vl_interface.build_qwenvl_inputs

            def capture_inputs(*call_args, **call_kwargs):
                inputs = original_build(*call_args, **call_kwargs)
                grids.append(inputs['image_grid_thw'].detach().cpu().tolist())
                return inputs

            def predict(current_state):
                torch.manual_seed(123)
                with torch.inference_mode():
                    return model.predict_action(images, instructions, state=current_state, return_subtask_logits=True)

            with patch.object(model.vj_encoder, 'get_vision_features', side_effect=AssertionError('Online policy called JEPA')), \
                 patch.object(model.qwen_vl_interface, 'build_qwenvl_inputs', side_effect=capture_inputs):
                baseline = predict(state)
                assert encoder_calls == [batch_size], encoder_calls
                changed_state = state.copy()
                changed_state[..., 0] += .5
                changed = predict(changed_state)
                delta = float(np.abs(changed['subtask_logits'] - baseline['subtask_logits']).max())
                assert delta > 0, 'State perturbation did not change subtask logits'
                assert np.isfinite(baseline['normalized_actions']).all()
                assert np.isfinite(baseline['subtask_logits']).all()
                for _ in range(args.warmup):
                    predict(state)
                torch.cuda.synchronize(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
                times = []
                for _ in range(args.iterations):
                    torch.cuda.synchronize(args.device)
                    started = time.perf_counter()
                    predict(state)
                    torch.cuda.synchronize(args.device)
                    times.append((time.perf_counter() - started) * 1000)
            hook.remove()
            assert all(value == batch_size for value in encoder_calls)
            assert len(encoder_calls) == 2 + args.warmup + args.iterations
            assert all(grid == [1, 24, 24] for call in grids for grid in call), grids
            result = {'batch_size': batch_size, 'image_grid_thw': grids[0], 'tokens_per_image_after_merge': 144,
                      'state_logit_max_delta': delta, 'state_encoder_calls_per_predict': 1, 'jepa_online_calls': 0,
                      'action_shape': list(baseline['normalized_actions'].shape), 'subtask_shape': list(baseline['subtask_logits'].shape),
                      'warmup': args.warmup, 'iterations': args.iterations,
                      'latency_ms': {'mean': float(np.mean(times)), 'p50': float(np.percentile(times, 50)),
                                     'p95': float(np.percentile(times, 95)), 'all': times},
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(args.device)}
            report['online'].append(result)
            print(json.dumps(result), flush=True)
        report['ok'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
