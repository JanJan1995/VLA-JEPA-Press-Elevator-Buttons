"""Aggregate only examples/pairs that actually carry supervised targets."""
import numpy as np
import torch


def action_sample_validity(examples, device=None, action_horizon=None):
    valid = []
    for example in examples:
        if "action_loss_valid" in example:
            mask = np.asarray(example["action_loss_valid"], dtype=bool)
        elif "action_is_pad" in example:
            mask = ~np.asarray(example["action_is_pad"], dtype=bool)
        else:
            mask = np.ones(len(example["action"]), dtype=bool)
        if mask.ndim != 1:
            raise ValueError("Action supervision validity must be a temporal vector")
        if action_horizon is not None:
            mask = mask[-action_horizon:]
        valid.append(bool(mask.any()))
    return torch.tensor(valid, dtype=torch.bool, device=device)


def valid_sample_mean(values, valid, weights=None, epsilon=1e-6):
    if values.ndim != 1 or valid.shape != values.shape:
        raise ValueError("Sample loss and validity must have matching [B] shape")
    values = values.float()
    valid = valid.to(device=values.device, dtype=torch.bool)
    if weights is None:
        weights = torch.ones_like(values)
    if weights.shape != values.shape:
        raise ValueError("Sample weights must match the [B] loss vector")
    effective_weights = torch.where(valid, weights.to(values), torch.zeros_like(values))
    safe_values = torch.where(valid, values, torch.zeros_like(values))
    return (safe_values * effective_weights).sum() / effective_weights.sum().clamp_min(epsilon)


def wm_valid_pair_count(examples, tubelet_size=2):
    count = 0
    for example in examples:
        if "video_frame_valid" in example:
            valid = np.asarray(example["video_frame_valid"], dtype=bool)
        elif "video_is_pad" in example:
            valid = ~np.asarray(example["video_is_pad"], dtype=bool)
        else:
            valid = np.ones(example["video"].shape[:2], dtype=bool)
        if valid.ndim != 2 or valid.shape[-1] % tubelet_size:
            raise ValueError("Video validity must be [V,T] with complete tubelets")
        blocks = valid.reshape(valid.shape[0], -1, tubelet_size).all(-1).all(0)
        count += int((blocks[:-1] & blocks[1:]).sum())
    return count
