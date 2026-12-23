"""Clean-prefix conditioning for noise-at-zero flow matching.

No learned parameters. Temporal target validity, clean conditioning and loss
validity are distinct. Each supervised sample retains a supervised postfix.
"""
import torch


def validate_max_delay(value, horizon):
    if type(value) is not int or not 0 <= value < horizon:
        raise ValueError('rtc_training_max_delay must be an integer in [0, action_horizon)')
    return value


def prefix_mask_from_lengths(lengths, batch, horizon, device, max_delay):
    lengths = torch.as_tensor(lengths, device=device)
    if lengths.shape != (batch,) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError('rtc_prefix_lengths must be an integer tensor [B]')
    if (lengths < 0).any() or (lengths > max_delay).any() or (lengths >= horizon).any():
        raise ValueError('RTC prefix length exceeds trained delay or leaves no postfix')
    return torch.arange(horizon, device=device)[None, :] < lengths[:, None]


def training_prefix_mask(valid, max_delay, training, lengths=None):
    batch, horizon = valid.shape
    validate_max_delay(max_delay, horizon)
    if lengths is None:
        if not training or not max_delay:
            return torch.zeros_like(valid)
        # Do not treat loss-invalid padding as clean context. Never consume the
        # last valid target: RA-BC / DDP sample denominators remain unchanged.
        positions = torch.arange(horizon, device=valid.device)[None, :]
        first_invalid = torch.where(~valid, positions, horizon).min(1).values
        last_valid = torch.where(valid, positions, 0).max(1).values
        cap = torch.minimum(first_invalid, last_valid).clamp(max=max_delay)
        lengths = (torch.rand(batch, device=valid.device) * (cap + 1)).long()
    mask = prefix_mask_from_lengths(lengths, batch, horizon, valid.device, max_delay)
    if (mask & ~valid).any() or (valid.any(1) & ~(valid & ~mask).any(1)).any():
        raise ValueError('RTC prefix must use valid targets and retain a valid postfix')
    return mask


def prepare_inference_prefix(prefix, lengths, reference, max_delay):
    batch, horizon, dim = reference.shape
    if prefix is None:
        if lengths is not None:
            raise ValueError('rtc_prefix_lengths requires rtc_action_prefix')
        return None, None
    if not max_delay:
        raise ValueError('Action prefix requires an RTC-trained checkpoint configuration')
    prefix = torch.as_tensor(prefix, device=reference.device, dtype=reference.dtype)
    if prefix.ndim != 3 or prefix.shape[0] != batch or prefix.shape[2] != dim or prefix.shape[1] > horizon:
        raise ValueError('rtc_action_prefix must have shape [B,K,action_dim], K <= horizon')
    if not torch.isfinite(prefix).all():
        raise ValueError('RTC action prefix contains nonfinite values')
    if lengths is None:
        lengths = torch.full((batch,), prefix.shape[1], device=reference.device, dtype=torch.long)
    mask = prefix_mask_from_lengths(lengths, batch, horizon, reference.device, max_delay)
    if (mask.sum(1) > prefix.shape[1]).any():
        raise ValueError('RTC prefix has fewer positions than requested')
    padded = torch.zeros_like(reference)
    padded[:, :prefix.shape[1]] = prefix
    return padded, mask


def token_timesteps(sample_times, prefix_mask, clean_time, context_tokens):
    """State/future query tokens retain sample time; only action prefix is clean."""
    if prefix_mask is None or not prefix_mask.any():
        return sample_times, sample_times  # Preserve legacy scalar path exactly.
    action_times = sample_times[:, None].expand_as(prefix_mask).clone()
    action_times = torch.where(prefix_mask, clean_time, action_times)
    context_times = sample_times[:, None].expand(-1, context_tokens)
    return action_times, torch.cat((context_times, action_times), dim=1)
