#!/usr/bin/env python3
"""Opt-in real-weight checks, without starting training or downloading models.

CPU strict-load (required before training):
    python scripts/preflight_vjepa21.py --checkpoint /path/to/complete-model.pt
Optional real encoder and predictor forward (choose the device explicitly):
    python scripts/preflight_vjepa21.py --checkpoint /path/to/complete-model.pt \
        --encoder /path/to/vjepa2.1-vitl-fpc64-384 --encoder-forward \
        --predictor-forward --device cuda:0

The checkpoint must be the project's flat state_dict, not Meta's encoder
weights. mmap avoids materializing unrelated Qwen/action/old encoder weights.
The predictor uses the production 12 layers, width 1024 and 8 attention heads.
This is not a full two-GPU training, optimizer or resume smoke test.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from starVLA.model.modules.world_model.vj2_predictor import VisionTransformerPredictorAC, predictor_rope_version_from_state_dict
from starVLA.model.modules.world_model.vjepa_encoder_adapter import VJEPAEncoderAdapter


def check_predictor(checkpoint_path, *, forward=False, device='cpu', dtype=torch.float32):
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    except Exception as exc:
        raise RuntimeError(
            f'Cannot read checkpoint {checkpoint_path}. Supply a complete torch.save '
            f'checkpoint; no partial recovery or random-weight fallback is performed. {exc}'
        ) from exc
    if not isinstance(checkpoint, dict):
        raise TypeError('Expected a flat checkpoint state_dict')
    prefix = 'vj_predictor.'
    state = {key[len(prefix):]: value for key, value in checkpoint.items() if key.startswith(prefix)}
    if not state:
        raise ValueError('Checkpoint contains no vj_predictor.* parameters')
    rope_version = predictor_rope_version_from_state_dict(state)
    predictor = VisionTransformerPredictorAC(
        rope_version=rope_version,
        img_size=(384, 384), patch_size=16, num_frames=2, tubelet_size=1,
        embed_dim=2048, action_embed_dim=2048, depth=12, num_heads=8,
        predictor_embed_dim=1024, num_add_tokens=8,
    )
    result = predictor.load_state_dict(state, strict=True)
    report = {'checkpoint': str(checkpoint_path), 'strict': True, 'rope_version': rope_version,
              'missing_keys': result.missing_keys, 'unexpected_keys': result.unexpected_keys,
              'parameter_tensors': len(state), 'grid': [24, 24],
              'attention_mask_shape': list(predictor.attn_mask.shape)}
    if forward:
        predictor = predictor.to(device=device, dtype=dtype).eval()
        x = torch.randn(1, 576, 2048, device=device, dtype=dtype, requires_grad=True)
        actions = torch.randn(1, 8, 2048, device=device, dtype=dtype, requires_grad=True)
        with torch.autocast(
            device_type=torch.device(device).type, dtype=dtype, enabled=dtype == torch.bfloat16,
        ):
            output = predictor(x, actions)
        assert output.shape == x.shape
        loss = (output.float() - torch.randn_like(output).float()).abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite predictor world-model loss')
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in predictor.parameters()):
            raise RuntimeError('Nonfinite predictor gradients')
        if x.grad is None or actions.grad is None or not torch.isfinite(x.grad).all() or not torch.isfinite(actions.grad).all():
            raise RuntimeError('Invalid predictor input gradients')
        report.update(output_shape=list(output.shape), world_model_loss=float(loss.detach()), backward_finite=True)
    return report


def check_encoder(path, *, forward=False, device='cpu', dtype=torch.float32):
    from transformers import AutoModel, AutoVideoProcessor
    encoder = AutoModel.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
    processor = None
    if encoder.config.model_type == 'vjepa2':
        processor = AutoVideoProcessor.from_pretrained(str(path), local_files_only=True)
    encoder = encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)
    adapter = VJEPAEncoderAdapter(encoder, processor)
    report = {'path': str(path), 'model_class': type(encoder).__name__,
              'model_type': adapter.model_type, 'image_size': adapter.image_size,
              'patch_size': adapter.patch_size, 'tubelet_size': adapter.tubelet_size,
              'hidden_size': adapter.hidden_size}
    if forward:
        # Two videos model the two cameras of one training sample; no images are downloaded.
        raw = torch.randint(0, 256, (2, 4, 3, adapter.image_size, adapter.image_size), dtype=torch.uint8)
        with torch.no_grad(), torch.autocast(
            device_type=torch.device(device).type, dtype=dtype, enabled=dtype == torch.bfloat16,
        ):
            features = adapter.encode(raw)
        expected_tokens = 2 * (adapter.image_size // adapter.patch_size) ** 2
        if tuple(features.shape) != (2, expected_tokens, 1024) or not torch.isfinite(features).all():
            raise RuntimeError(f'Invalid encoder features: {tuple(features.shape)}')
        # Explicit view concatenation validates the planned token-width contract.
        fused = torch.cat((features[0:1], features[1:2]), dim=-1)
        report.update(encoder_output_shape=list(features.shape), fused_shape=list(fused.shape),
                      input_state_shape=list(fused[:, :expected_tokens // 2].shape), finite=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, help='Complete legacy VLA-JEPA flat state_dict; strict predictor check runs on CPU')
    parser.add_argument('--encoder', type=Path, help='Opt in to loading this local encoder (uses trust_remote_code=True)')
    parser.add_argument('--encoder-forward', action='store_true')
    parser.add_argument('--predictor-forward', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if not args.checkpoint and not args.encoder:
        parser.error('provide --checkpoint and/or --encoder')
    if args.encoder_forward and not args.encoder:
        parser.error('--encoder-forward requires --encoder')
    if args.predictor_forward and not args.checkpoint:
        parser.error('--predictor-forward requires --checkpoint')
    torch.set_num_threads(args.threads)
    report = {'ok': True, 'device': args.device, 'dtype': args.dtype, 'checks': {}}
    dtype = getattr(torch, args.dtype)
    for name, path, function, forward in (
        ('predictor', args.checkpoint, check_predictor, args.predictor_forward),
        ('encoder', args.encoder, check_encoder, args.encoder_forward),
    ):
        if path is None:
            continue
        try:
            report['checks'][name] = function(path, forward=forward, device=args.device, dtype=dtype)
        except Exception as exc:
            report['ok'] = False
            report['checks'][name] = {'error': f'{type(exc).__name__}: {exc}'}
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + '\n')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
