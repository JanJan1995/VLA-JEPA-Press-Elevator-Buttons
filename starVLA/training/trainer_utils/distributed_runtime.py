"""Validate launcher intent before constructing pretrained VLA weights."""
import os


def distributed_layout(config, accelerator, environ=None):
    environ = os.environ if environ is None else environ
    trainer = config.trainer
    world = int(accelerator.num_processes)
    rank = int(accelerator.process_index)
    local_rank = int(accelerator.local_process_index)
    expected = trainer.get('expected_world_size')
    if expected is not None and world != int(expected):
        raise ValueError(f'Launcher world size {world} differs from expected_world_size={expected}')
    visible = environ.get('CUDA_VISIBLE_DEVICES', '')
    expected_visible = trainer.get('expected_visible_devices')
    if expected_visible is not None and visible != str(expected_visible):
        raise ValueError(f'CUDA_VISIBLE_DEVICES={visible} differs from reviewed {expected_visible}')
    batch = int(config.datasets.vla_data.per_device_batch_size)
    ga = int(trainer.gradient_accumulation_steps)
    return {'world_size': world, 'rank': rank, 'local_rank': local_rank, 'device': str(accelerator.device),
            'visible_devices': visible, 'per_device_batch_size': batch, 'gradient_accumulation_steps': ga,
            'effective_batch_size': batch*world*ga, 'model_initialization_seed': int(config.get('seed',42)),
            'sampler_seed': int(config.get('seed',42)), 'training_seed': int(config.get('seed',42))+rank,
            'sharding_owner': 'Accelerate.prepare', 'split_batches': False, 'even_batches': True}
