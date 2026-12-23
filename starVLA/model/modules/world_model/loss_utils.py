"""Temporal validity reductions shared by flow matching and JEPA supervision."""
import torch


def masked_temporal_mean(values, valid):
    if values.ndim != 2 or valid.shape != values.shape:
        raise ValueError("Expected values and validity with matching [B,H] shapes")
    valid = valid.to(device=values.device, dtype=torch.bool)
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    return torch.where(valid, values, torch.zeros_like(values)).sum(-1) / valid.sum(-1).clamp_min(1)


def video_pair_validity(frame_valid, tubelet_size=2):
    if frame_valid.ndim != 3 or frame_valid.shape[-1] % tubelet_size:
        raise ValueError("Video validity must be [B,V,T] with complete tubelets")
    b, v, t = frame_valid.shape
    blocks = frame_valid.bool().reshape(b, v, t // tubelet_size, tubelet_size).all(-1).all(1)
    return blocks[:, :-1] & blocks[:, 1:]


def masked_world_model_loss(prediction, target, pair_valid):
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("WM prediction and target must match [B,T,S,D]")
    if pair_valid.shape != prediction.shape[:2]:
        raise ValueError("WM pair validity must match [B,T]")
    valid = pair_valid.to(device=prediction.device, dtype=torch.bool)
    # Mask before arithmetic so invalid values cannot introduce NaNs.
    difference = torch.where(valid[..., None, None], prediction.float() - target.float(), 0.0)
    return difference.abs().sum() / (valid.sum().clamp_min(1) * prediction.shape[2] * prediction.shape[3])
