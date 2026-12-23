"""Borong-only exported-PT server; run on H200 through SSH, never on the robot."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import yaml

from deploy.borong.compatibility import normalization_digest
from deploy.borong.contract import CONTRACT
from deploy.borong.policy import BorongPolicy, validate_config


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_policy(checkpoint, device, seed):
    import torch
    from omegaconf import OmegaConf
    from deploy.borong.checkpoint import resolve_inference_checkpoint, load_state
    path, bundle = resolve_inference_checkpoint(checkpoint)
    config = yaml.safe_load((bundle / 'config.yaml').read_text())
    statistics = json.loads((bundle / 'dataset_statistics.json').read_text())
    validate_config(config)
    if normalization_digest(statistics) != CONTRACT['normalization_sha256']:
        raise ValueError('Checkpoint normalization differs from Borong client baseline')
    identities = {
        'training_config_sha256': file_sha256(bundle / 'config.yaml'),
        'dataset_statistics_sha256': file_sha256(bundle / 'dataset_statistics.json'),
        'weights_sha256': file_sha256(path),
    }
    logging.info('Loading exported Borong PT: %s; identities=%s', path, identities)
    # Only flat tensors are accepted; preserve the H7 five-joint contract.
    state = load_state(path)
    model_config = OmegaConf.create(config)
    model_config.trainer.pretrained_checkpoint = None
    from starVLA.model.framework import build_framework
    model = build_framework(model_config)
    model.load_state_dict(state, strict=True)
    del state
    model.norm_stats = statistics
    model.requires_grad_(False).to(device=device, dtype=torch.bfloat16).eval()
    from deploy.borong.task_rng import seed_inference_once
    seed_inference_once(seed)
    return BorongPolicy(model, config, statistics, identities, path, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.server.json')))
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text())
    gpu = settings['physical_gpu']
    seed = settings['seed']
    if type(gpu) is not int or gpu < 0:
        raise ValueError('physical_gpu must be a nonnegative integer')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    import torch
    torch.set_num_threads(4)
    policy = load_policy(settings['checkpoint'], 'cuda:0', seed)
    if settings.get('warmup', True):
        import numpy as np
        from deploy.borong.config import resolve_task_prompt
        low, high = (np.asarray(policy.stats['state'][k], dtype=np.float32) for k in ('min', 'max'))
        # Synthetic images only; no robot access and no task RNG is consumed.
        result = policy.infer(dict(
            global_=None, **{'global': np.zeros((480, 640, 3), dtype=np.uint8)},
            wrist=np.zeros((480, 640, 3), dtype=np.uint8),
            state=(low + high) / 2, prompt=resolve_task_prompt(32),
        ))
        logging.info('Warmup passed: action=%s phase=%s', result['action'].shape,
                     result['phase_probabilities'].shape)
    from deploy.borong.transport import BorongWebsocketPolicyServer
    logging.info('Borong ready: GPU=%s metadata=%s', gpu, policy.metadata)
    BorongWebsocketPolicyServer(policy, host=settings['host'], port=settings['port'],
                               metadata=policy.metadata).serve_forever()


if __name__ == '__main__':
    main()
