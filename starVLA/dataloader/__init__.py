import json
import logging
import os
from functools import partial
import torch
import numpy as np
from torch.utils.data import DataLoader
import numpy as np
import torch.distributed as dist
from pathlib import Path
from starVLA.dataloader.vlm_datasets import make_vlm_dataloader

logger = logging.getLogger(__name__)

def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        for _, stats in dataset_statistics.items():
            for k in stats["action"].keys():
                if isinstance(stats["action"][k], np.ndarray):
                    stats["action"][k] = stats["action"][k].tolist()
            if "proprio" in stats:
                for k in stats["proprio"].keys():
                    if isinstance(stats["proprio"][k], np.ndarray):
                        stats["proprio"][k] = stats["proprio"][k].tolist()
            if "num_trajectories" in stats:
                if isinstance(stats["num_trajectories"], np.ndarray):
                    stats["num_trajectories"] = stats["num_trajectories"].item()
            if "num_transitions" in stats:
                if isinstance(stats["num_transitions"], np.ndarray):
                    stats["num_transitions"] = stats["num_transitions"].item()
        json.dump(dataset_statistics, f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")



def build_dataloader(cfg, dataset_py="lerobot_datasets_oxe"): # TODO now here only is get dataset, we need mv dataloader to here

    if dataset_py == "lerobot_datasets":
        from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn
        vla_dataset_cfg = cfg.datasets.vla_data

        vla_dataset = get_vla_dataset(
            data_cfg=vla_dataset_cfg,
            action_horizon=cfg.framework.action_model.action_horizon,
            video_horizon=cfg.framework.vj2_model.num_frames)
        
        vla_train_dataloader = DataLoader(
            vla_dataset,
            batch_size=cfg.datasets.vla_data.per_device_batch_size,
            collate_fn=collate_fn,
            num_workers=8,
            # shuffle=True
        )        
        if dist.get_rank() == 0: 
            
            output_dir = Path(cfg.output_dir)
            vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return vla_train_dataloader
    elif dataset_py == "vlm_datasets":
        vlm_data_module = make_vlm_dataloader(cfg)
        vlm_train_dataloader = vlm_data_module["train_dataloader"]
        
        return vlm_train_dataloader
    elif dataset_py == "lerobot_v3_datasets":
        from starVLA.dataloader.lerobot_v3_datasets import get_lerobot_v3_datasets, collate_fn
        vla_dataset_cfg = cfg.datasets.vla_data

        vla_dataset = get_lerobot_v3_datasets(
            data_cfg=vla_dataset_cfg,
            action_horizon=cfg.framework.action_model.action_horizon,
            video_horizon=cfg.framework.vj2_model.num_frames,
            sample_weighting_cfg=cfg.trainer.get("sample_weighting", None),
        )

        # Accelerate is the sole rank sharding owner for LeRobot v3.
        # prepare_data configures one seedable shuffle shared by all ranks.
        vla_train_dataloader = DataLoader(
            vla_dataset,
            batch_size=cfg.datasets.vla_data.per_device_batch_size,
            collate_fn=collate_fn,
            num_workers=cfg.datasets.vla_data.get("num_workers", 8),
            shuffle=True,
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            output_dir = Path(cfg.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            save_dataset_statistics(vla_dataset.dataset_statistics, output_dir)
        return vla_train_dataloader
    elif dataset_py == "video_datasets":
        from starVLA.dataloader.video_datasets import VideoFolderDataset, collate_fn

        video_dataset_cfg = cfg.datasets.video_data

        video_dataset = VideoFolderDataset(
            video_dir=video_dataset_cfg.video_dir,
            text_file=video_dataset_cfg.text_file,
            n_frames=cfg.framework.vj2_model.num_frames,
            extensions=tuple(video_dataset_cfg.extensions),
            crop_h_size=video_dataset_cfg.video_resolution_size,
            crop_w_size=video_dataset_cfg.video_resolution_size,
            max_retry=10,
        )

        video_collate_fn = partial(collate_fn, 
            n_views=2,
            resolution_size=video_dataset_cfg.resolution_size)

        train_sampler = torch.utils.data.distributed.DistributedSampler(video_dataset, shuffle=True)

        video_train_dataloader = DataLoader(
            video_dataset,
            batch_size=video_dataset_cfg.per_device_batch_size,
            collate_fn=video_collate_fn,
            num_workers=16,
            sampler=train_sampler,
        )        
    return video_train_dataloader


def build_train_eval_dataloaders(cfg):
    """Build the LeRobot v3 train/eval loaders from an episode-level split."""
    from starVLA.dataloader.lerobot_v3_datasets import (
        collate_fn,
        get_lerobot_v3_train_eval_datasets,
    )

    data_cfg = cfg.datasets.vla_data
    if data_cfg.dataset_py != "lerobot_v3_datasets":
        raise ValueError("Independent train/eval splitting currently requires lerobot_v3_datasets")

    train_dataset, eval_dataset, split_manifest = get_lerobot_v3_train_eval_datasets(
        data_cfg=data_cfg,
        action_horizon=cfg.framework.action_model.action_horizon,
        video_horizon=cfg.framework.vj2_model.num_frames,
        eval_ratio=float(data_cfg.eval_ratio),
        split_seed=int(data_cfg.get("split_seed", cfg.get("seed", 42))),
        sample_weighting_cfg=cfg.trainer.get("sample_weighting", None),
    )

    # Keep full datasets here; Accelerate shards their batches exactly once.
    loader_kwargs = {
        "batch_size": data_cfg.per_device_batch_size,
        "collate_fn": collate_fn,
        "num_workers": data_cfg.get("num_workers", 8),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs,
    )
    eval_loader = DataLoader(
        eval_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    if not dist.is_initialized() or dist.get_rank() == 0:
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_dataset_statistics(train_dataset.dataset_statistics, output_dir)
        with (output_dir / "dataset_split.json").open("w", encoding="utf-8") as handle:
            json.dump(split_manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        if train_dataset.sample_weighting_statistics is not None:
            with (output_dir / "sample_weighting_statistics.json").open("w", encoding="utf-8") as handle:
                json.dump(train_dataset.sample_weighting_statistics, handle, indent=2, ensure_ascii=False)
                handle.write("\n")

    return train_loader, eval_loader
