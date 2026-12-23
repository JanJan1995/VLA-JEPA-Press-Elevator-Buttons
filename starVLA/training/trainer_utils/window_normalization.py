"""Normalize each objective across a complete distributed accumulation window."""
import torch
import torch.distributed as dist

from .loss_aggregation import action_sample_validity, wm_valid_pair_count


def action_weights(batch, horizon, weighted, device):
    valid = action_sample_validity(batch, device=device, action_horizon=horizon)
    weights = torch.tensor([x["sarm_weight"] for x in batch], device=device, dtype=torch.float32) if weighted else torch.ones(len(batch), device=device)
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Action sample weights must be finite and nonnegative")
    return torch.where(valid, weights, 0.0)


class WindowNormalization:
    """Compensate DDP rank averaging and DeepSpeed/Accelerate GA division.

    Prefetch only the CPU batches: no retained model graphs are needed. The
    denominator is constant w.r.t. model parameters and covers every microbatch
    on every rank in this optimizer update. Empty supervision yields zero loss.
    """
    @classmethod
    def from_batches(cls, batches, action_horizon, weighted, device, epsilon=1e-6):
        if not batches:
            raise ValueError("An accumulation window cannot be empty")
        result = cls()
        result.horizon, result.weighted = action_horizon, weighted
        result.epsilon = epsilon
        result.world_size = dist.get_world_size() if dist.is_initialized() else 1
        result.accumulation_steps = len(batches)
        result.scale = result.world_size * result.accumulation_steps
        # The first three entries remain the objective denominators. Extra
        # sufficient statistics share this one all-reduce across ranks/GA.
        counts = torch.zeros(9, dtype=torch.float64, device=device)
        for batch in batches:
            weights = action_weights(batch, action_horizon, weighted, device)
            counts[0] += weights.double().sum()
            counts[1] += wm_valid_pair_count(batch)
            counts[2] += sum(int(item.get("stage_dense", 0)) != -100 for item in batch)
            counts[8] += len(batch)
            counts[3] += action_sample_validity(batch, device=device, action_horizon=action_horizon).sum()
            counts[4] += (weights == 0).sum()
            counts[5] += (weights == 1).sum()
            if weighted:
                progress = torch.tensor([item.get("sarm_progress_delta", float("nan")) for item in batch], dtype=torch.float64, device=device)
                finite = torch.isfinite(progress)
                counts[6] += torch.where(finite, progress, 0.0).sum()
                counts[7] += finite.sum()
        if dist.is_initialized():
            dist.all_reduce(counts)
        result.denominators = counts[:3]
        result._statistics_counts = counts
        return result

    def statistics(self):
        """Global window counts and sample-weight statistics, not micro means.

        Weight mean/fractions include every consumed sample in the denominator;
        invalid-action samples have effective weight zero. Progress averages
        only finite deltas; no finite values produces mean/count = 0/0.
        """
        weight_sum, _, stage_valid, valid, zero, full, progress_sum, progress_count, samples = self._statistics_counts.tolist()
        metrics = {"sample_count": int(samples), "action_valid_samples": int(valid)}
        if self.weighted:
            metrics.update({
                "sample_weight_mean": weight_sum / max(samples, 1),
                "sample_weight_zero_fraction": zero / max(samples, 1),
                "sample_weight_full_fraction": full / max(samples, 1),
                "sarm_progress_delta_mean": progress_sum / max(progress_count, 1),
                "sarm_progress_delta_finite_count": int(progress_count),
            })
        return metrics

    def losses(self, output, batch):
        values = output["action_loss"].float()
        if values.ndim != 1 or values.numel() != len(batch):
            raise ValueError("Expected one action loss per original example")
        weights = action_weights(batch, self.horizon, self.weighted, values.device)
        action_sum = (torch.where(weights > 0, values, 0.0) * weights).sum()
        denominators = self.denominators.to(device=values.device, dtype=torch.float32)
        losses = {
            "action_loss": action_sum * (self.scale / denominators[0].clamp_min(self.epsilon)),
            "wm_loss": output["wm_loss"].float() * (self.scale * wm_valid_pair_count(batch) / denominators[1].clamp_min(1)),
        }
        if "subtask_loss" in output:
            stage_count = sum(int(item.get("stage_dense", 0)) != -100 for item in batch)
            losses["subtask_loss"] = output["subtask_loss"].float() * (self.scale * stage_count / denominators[2].clamp_min(1))
        return losses
