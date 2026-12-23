"""Validate a user-configured dataset and prepare a single-GPU training recipe."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf


def register(cfg):
    from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
    name = cfg.template.dataset_name
    if not name or name == 'EDIT_ME' or Path(name).name != name:
        raise ValueError('Set template.dataset_name to the dataset directory name')
    DATASET_NAMED_MIXTURES[cfg.datasets.vla_data.data_mix] = [(name, 1., 'joint_space')]


def prepare(config):
    from starVLA.dataloader.lerobot_v3_datasets import get_lerobot_v3_datasets
    cfg = OmegaConf.load(config)
    if '/path/to/' in OmegaConf.to_yaml(cfg) or 'EDIT_ME' in OmegaConf.to_yaml(cfg):
        raise ValueError('Replace all /path/to/ and EDIT_ME placeholders before preparing')
    if cfg.trainer.expected_world_size != 1:
        raise ValueError('This template prepares a single-GPU run')
    if not cfg.datasets.vla_data.load_all_data_for_training or cfg.datasets.vla_data.eval_ratio != 0:
        raise ValueError('This template uses all episodes, without a validation split')
    if cfg.trainer.is_resume:
        raise ValueError('Full checkpoint resumption requires a separately reviewed configuration')
    if cfg.wandb_mode == 'online':
        raise ValueError('H200 is offline; use disabled/offline W&B and a separate upload relay')
    register(cfg)
    data = get_lerobot_v3_datasets(cfg.datasets.vla_data,
        cfg.framework.action_model.action_horizon, cfg.framework.vj2_model.num_frames,
        cfg.trainer.sample_weighting)
    batch = int(cfg.datasets.vla_data.per_device_batch_size)
    ga = int(cfg.trainer.gradient_accumulation_steps)
    epochs = int(cfg.trainer.epochs)
    if min(batch, ga, epochs) < 1 or not len(data):
        raise ValueError('Batch, accumulation, epochs and dataset length must be positive')
    cfg.trainer.expected_train_anchors = len(data)
    cfg.trainer.max_train_steps = math.ceil(epochs * math.ceil(len(data) / batch) / ga)
    cfg.trainer.num_warmup_steps = math.ceil(cfg.trainer.max_train_steps * cfg.template.warmup_ratio)
    cfg.framework.vj2_model.provenance_lock = str(
        (ROOT / cfg.framework.vj2_model.provenance_lock).resolve())
    out = config.parent / 'preparation'
    out.mkdir(exist_ok=True)
    OmegaConf.save(cfg, out / 'train.yaml')
    ds = json.loads((config.parent / 'ds_config.json').read_text())
    ds.update(train_micro_batch_size_per_gpu=batch, gradient_accumulation_steps=ga,
              train_batch_size=batch * ga, gradient_clipping=float(cfg.trainer.gradient_clipping))
    (out / 'ds_config.json').write_text(json.dumps(ds, indent=2) + '\n')
    accelerator = dict(compute_environment='LOCAL_MACHINE', distributed_type='DEEPSPEED',
        num_machines=1, num_processes=1, machine_rank=0, gpu_ids='all', use_cpu=False,
        main_training_function='main', rdzv_backend='static', same_network=True,
        deepspeed_config=dict(deepspeed_config_file=str((out / 'ds_config.json').resolve()),
                             deepspeed_multinode_launcher='standard', zero3_init_flag=False))
    OmegaConf.save(OmegaConf.create(accelerator), out / 'accelerate.yaml')
    report = dict(train_anchors=len(data), max_train_steps=cfg.trainer.max_train_steps,
                  effective_batch=batch * ga, sample_weighting=data.sample_weighting_statistics,
                  training_started=False)
    (out / 'statistics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('train.yaml'))
    prepare(parser.parse_args().config.resolve())
