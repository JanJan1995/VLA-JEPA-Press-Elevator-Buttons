#!/usr/bin/env python3
"""Opt-in real-weight P0 validation; never launches training or downloads models.

Example (run on the GPU server):
  python scripts/validate_vjepa_p0.py --encoder /path/to/vjepa2.1-vitl-fpc64-384 \
    --checkpoint /path/to/VLA-JEPA-pretrain.pt --device cuda:0 --batches 1 2 8 \
    --report /path/to/p0_validation.json

Action-query gradients below are measured at the predictor input, not at a
selected Qwen layer. Full WM/FM shared-Qwen gradient cosine belongs to the
controlled training comparison. Official/HF weight parity is a separate check.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModel, AutoVideoProcessor

from starVLA.model.modules.world_model.vjepa_encoder_adapter import VJEPAEncoderAdapter, load_vjepa_encoder
from starVLA.model.modules.world_model.vj2_predictor import VisionTransformerPredictorAC
from starVLA.model.modules.world_model.loss_utils import masked_world_model_loss


def summary(value):
    value = value.detach().float()
    return {'shape': list(value.shape), 'mean': float(value.mean()),
            'std': float(value.std()), 'min': float(value.min()), 'max': float(value.max()),
            'finite': bool(torch.isfinite(value).all())}


def autocast(device, dtype):
    return torch.autocast(torch.device(device).type, dtype=dtype, enabled=dtype == torch.bfloat16)


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    parser.add_argument('--batches', nargs='+', type=int, default=[1, 2, 8])
    parser.add_argument('--seed', type=int, default=31415)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if any(batch < 1 for batch in args.batches):
        parser.error('batch sizes must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    report = {'ok': False, 'encoder': str(args.encoder), 'checkpoint': str(args.checkpoint),
              'device': args.device, 'dtype': args.dtype, 'seed': args.seed,
              'batch_checks': [], 'gradient_scope': 'predictor and action-query input; not full Qwen'}
    try:
        encoder = load_vjepa_encoder(str(args.encoder), trust_remote_code=True)
        encoder.requires_grad_(False).eval().to(args.device)
        processor = AutoVideoProcessor.from_pretrained(str(args.encoder), local_files_only=True) if encoder.config.model_type == 'vjepa2' else None
        adapter = VJEPAEncoderAdapter(encoder, processor)
        size = adapter.image_size
        spatial = (size // adapter.patch_size) ** 2
        report.update(model_type=adapter.model_type, image_size=size, spatial_tokens=spatial)
        raw = torch.randint(0, 256, (1, 2, 4, 3, size, size), dtype=torch.uint8)
        changed = raw.clone()
        changed[:, :, 2:] = 255 - changed[:, :, 2:]
        with torch.no_grad(), autocast(args.device, dtype):
            ctx = adapter.encode_context(raw[:, :, :2])
            repeated = adapter.encode_context(raw[:, :, :2])
            perturbed_ctx = adapter.encode_context(changed[:, :, :2])
            target = adapter.encode_teacher(raw)[:, :, 1:]
            perturbed_target = adapter.encode_teacher(changed)[:, :, 1:]
        context_error = float((ctx - perturbed_ctx).abs().max())
        repeat_error = float((ctx - repeated).abs().max())
        target_delta = float((target - perturbed_target).abs().max())
        torch.testing.assert_close(ctx, perturbed_ctx, rtol=0, atol=0)
        torch.testing.assert_close(ctx, repeated, rtol=0, atol=0)
        assert target_delta > 1e-5, 'Target did not respond to changed target pixels'
        report['leakage'] = {'context_max_error': context_error, 'repeat_max_error': repeat_error,
                             'teacher_target_max_delta': target_delta,
                             'context': summary(ctx), 'target': summary(target)}
        del raw, changed, ctx, repeated, perturbed_ctx, target, perturbed_target

        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
        warm_state = {key[len('vj_predictor.'):]: value for key, value in checkpoint.items() if key.startswith('vj_predictor.')}
        if not warm_state:
            raise ValueError('Checkpoint contains no vj_predictor.* parameters')
        for batch in args.batches:
            if torch.device(args.device).type == 'cuda':
                torch.cuda.reset_peak_memory_stats(args.device)
            synchronize(args.device)
            started = time.perf_counter()
            raw = torch.randint(0, 256, (batch, 2, 4, 3, size, size), dtype=torch.uint8)
            with torch.no_grad(), autocast(args.device, dtype):
                ctx = adapter.fuse_views(adapter.encode_context(raw[:, :, :2]))
                target = adapter.fuse_views(adapter.encode_teacher(raw))[:, 1:]
            assert tuple(ctx.shape) == (batch, 1, spatial, 2048)
            assert tuple(target.shape) == tuple(ctx.shape)
            assert torch.isfinite(ctx).all() and torch.isfinite(target).all()
            check = {'batch_size': batch, 'context': summary(ctx), 'target': summary(target), 'predictors': {}}
            for mode in ('warm', 'fresh'):
                torch.manual_seed(args.seed)
                predictor = VisionTransformerPredictorAC(
                    img_size=(size, size), patch_size=adapter.patch_size,
                    num_frames=2, tubelet_size=1, embed_dim=2048,
                    action_embed_dim=2048, predictor_embed_dim=1024,
                    depth=12, num_heads=8, num_add_tokens=8,
                )
                if mode == 'warm':
                    loaded = predictor.load_state_dict(warm_state, strict=True)
                    assert not loaded.missing_keys and not loaded.unexpected_keys
                predictor.to(args.device).train()
                actions = torch.randn(batch, 8, 2048, device=args.device, requires_grad=True)
                with autocast(args.device, dtype):
                    predicted = predictor(ctx.flatten(1, 2), actions).reshape_as(target)
                    loss = masked_world_model_loss(predicted, target, torch.ones(batch, 1, device=args.device, dtype=torch.bool))
                assert torch.isfinite(loss)
                loss.backward()
                assert actions.grad is not None and torch.isfinite(actions.grad).all()
                assert actions.grad.norm() > 0
                gradients = [parameter.grad for parameter in predictor.parameters() if parameter.grad is not None]
                assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
                assert all(parameter.grad is None for parameter in encoder.parameters())
                assert not encoder.training
                check['predictors'][mode] = {
                    'loss': float(loss.detach()), 'output': summary(predicted),
                    'action_query_grad_norm': float(actions.grad.float().norm()),
                    'predictor_grad_norm': float(torch.stack([gradient.float().norm() ** 2 for gradient in gradients]).sum().sqrt()),
                    'encoder_has_grad': False, 'encoder_training': encoder.training,
                }
                del predictor, actions, predicted, loss, gradients
                gc.collect()
            synchronize(args.device)
            check['seconds'] = time.perf_counter() - started
            if torch.device(args.device).type == 'cuda':
                check['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(args.device)
                check['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(args.device)
            report['batch_checks'].append(check)
            print(json.dumps(check), flush=True)
            del ctx, target, raw
        report['ok'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
