# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025]. 
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT



from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from starVLA.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT
from starVLA.model.modules.world_model.loss_utils import masked_temporal_mean
from starVLA.model.modules.action_model.flow_matching_head.trained_rtc import (
    validate_max_delay, training_prefix_mask, prepare_inference_prefix, token_timesteps,
)

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss, use diffusers package will be simple


def rotation_6d_rows_to_matrix(rotation_6d: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project first-two-row Rot6D values onto SO(3) with Gram-Schmidt."""

    if rotation_6d.shape[-1] != 6:
        raise ValueError(f"Expected Rot6D with last dimension 6, got {tuple(rotation_6d.shape)}")
    row0 = F.normalize(rotation_6d[..., :3], dim=-1, eps=eps)
    row1_raw = rotation_6d[..., 3:]
    row1_orthogonal = row1_raw - (row0 * row1_raw).sum(dim=-1, keepdim=True) * row0
    row1 = F.normalize(row1_orthogonal, dim=-1, eps=eps)
    row2 = torch.cross(row0, row1, dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def so3_geodesic_auxiliary_loss(
    predicted_rotation_6d: torch.Tensor,
    target_rotation_6d: torch.Tensor,
    action_loss_valid: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample SO(3) loss and mean angular error in degrees."""

    predicted_matrix = rotation_6d_rows_to_matrix(predicted_rotation_6d.to(torch.float32))
    target_matrix = rotation_6d_rows_to_matrix(target_rotation_6d.to(torch.float32))
    relative = predicted_matrix @ target_matrix.transpose(-1, -2)
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    valid = torch.ones_like(cosine, dtype=torch.bool) if action_loss_valid is None else action_loss_valid
    loss_per_sample = masked_temporal_mean(1.0 - cosine, valid)
    angle_per_sample = masked_temporal_mean(torch.rad2deg(torch.acos(cosine.detach())), valid)
    return loss_per_sample, angle_per_sample

class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)



class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,) or per-action (B,T)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        elif timesteps.shape != (B, T):
            raise ValueError("Expected timesteps with shape [B] or [B,T]")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x



class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}

class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.hidden_size = config.hidden_size # 是不要和 Q对齐？
        self.full_config = full_config
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]
        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.future_action_window_size + 1
        if config.action_horizon != self.action_horizon:
            raise ValueError("action_horizon must equal future_action_window_size + 1")
        self.rtc_training_max_delay = validate_max_delay(
            config.get("rtc_training_max_delay", 0), self.action_horizon)
        if self.rtc_training_max_delay and (not diffusion_model_cfg.get("interleave_self_attention", False)
                or diffusion_model_cfg.get("num_layers", 12) < 2):
            raise ValueError("Trained RTC requires action-token self-attention to condition on the prefix")
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = MLP(
            input_dim=config.state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        ) if config.state_dim else None

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config

        rotation_loss_cfg = config.get("rotation_loss", {})
        self.rotation_loss_enabled = bool(rotation_loss_cfg.get("enabled", False))
        self.rotation_loss_weight = float(rotation_loss_cfg.get("weight", 0.0))
        self.rotation_start_dim = int(rotation_loss_cfg.get("start_dim", 3))
        self.rotation_dim = int(rotation_loss_cfg.get("rotation_dim", 6))
        if self.rotation_loss_weight < 0:
            raise ValueError(f"rotation_loss.weight must be non-negative, got {self.rotation_loss_weight}")
        if self.rotation_loss_enabled:
            if self.rotation_dim != 6:
                raise ValueError(f"SO(3) auxiliary loss requires rotation_dim=6, got {self.rotation_dim}")
            if self.rotation_start_dim < 0 or self.rotation_start_dim + 6 > self.action_dim:
                raise ValueError(
                    "SO(3) Rot6D slice is outside the action vector: "
                    f"start={self.rotation_start_dim}, action_dim={self.action_dim}"
                )

        # Train-split statistics are runtime metadata, not learned weights.
        # Non-persistent buffers keep older checkpoints strictly loadable.
        self.register_buffer("_action_norm_low", torch.empty(0), persistent=False)
        self.register_buffer("_action_norm_high", torch.empty(0), persistent=False)

    def configure_action_normalization_stats(self, action_stats: dict) -> None:
        """Attach train-split min/max stats needed for physical Rot6D loss."""

        if not self.rotation_loss_enabled:
            return
        if "min" not in action_stats or "max" not in action_stats:
            raise KeyError("SO(3) auxiliary loss requires action min/max normalization statistics")
        low = torch.as_tensor(action_stats["min"], dtype=torch.float32)
        high = torch.as_tensor(action_stats["max"], dtype=torch.float32)
        if low.shape != (self.action_dim,) or high.shape != (self.action_dim,):
            raise ValueError(
                f"Expected {self.action_dim}D action statistics, got min={tuple(low.shape)} max={tuple(high.shape)}"
            )
        start = self.rotation_start_dim
        stop = start + self.rotation_dim
        if not torch.isfinite(low[start:stop]).all() or not torch.isfinite(high[start:stop]).all():
            raise ValueError("Rot6D normalization statistics contain NaN or Inf")
        if not torch.all(high[start:stop] > low[start:stop]):
            raise ValueError("Every Rot6D normalization range must be strictly positive")
        mask = action_stats.get("mask")
        if mask is not None and not all(bool(value) for value in mask[start:stop]):
            raise ValueError("SO(3) auxiliary loss expects all six Rot6D dimensions to be normalized")
        self._action_norm_low = low
        self._action_norm_high = high

    def _denormalize_action_for_geometry(self, normalized_action: torch.Tensor) -> torch.Tensor:
        if self._action_norm_low.numel() != self.action_dim:
            raise RuntimeError(
                "SO(3) auxiliary loss is enabled but action normalization statistics were not configured"
            )
        low = self._action_norm_low.to(device=normalized_action.device, dtype=torch.float32)
        high = self._action_norm_high.to(device=normalized_action.device, dtype=torch.float32)
        normalized_action = normalized_action.to(torch.float32)
        # Do not clip here: clipping would make out-of-range training
        # predictions receive zero gradient through this auxiliary loss.
        return 0.5 * (normalized_action + 1.0) * (high - low) + low

    def encode_state(self, state, batch_size=None):
        """Encode each current state once; callers may share the live feature graph."""
        if self.state_encoder is None or state is None:
            raise ValueError("A configured state encoder and current state are required")
        if state.ndim == 2:
            state = state.unsqueeze(1)
        expected_dim = int(self.config.state_dim)
        if state.ndim != 3 or state.shape[1:] != (1, expected_dim):
            raise ValueError(f"Current state must be [B,1,{expected_dim}] or [B,{expected_dim}]")
        if batch_size is not None and state.shape[0] != batch_size:
            raise ValueError("Current state batch does not match the image batch")
        if not torch.isfinite(state).all():
            raise ValueError("Current state must be finite")
        parameter = next(self.state_encoder.parameters())
        features = self.state_encoder(state.to(device=parameter.device, dtype=parameter.dtype))
        self._validate_state_features(features, state.shape[0])
        return features

    def _validate_state_features(self, state_features, batch_size):
        if state_features.ndim != 3 or state_features.shape != (batch_size, 1, self.input_embedding_dim):
            raise ValueError(f"State features must be [B,1,{self.input_embedding_dim}]")
        if not torch.isfinite(state_features).all():
            raise ValueError("State features must be finite")

    def _resolve_state_features(self, state, state_features, batch_size):
        if state is not None and state_features is not None:
            raise ValueError("Provide either state or precomputed state_features, not both")
        if state_features is not None:
            self._validate_state_features(state_features, batch_size)
            return state_features
        return self.encode_state(state, batch_size) if state is not None else None

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)


    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        reduction: str = "mean",
        return_loss_components: bool = False,
        action_loss_valid: torch.Tensor = None,
        state_features: torch.Tensor = None,
        rtc_prefix_lengths: torch.Tensor = None,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, D_action)
        """
        device = vl_embs.device
        if actions.shape != (vl_embs.shape[0], self.action_horizon, self.action_dim):
            raise ValueError("actions must match configured [B,action_horizon,action_dim]")

        if action_loss_valid is None:
            action_loss_valid = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
        if action_loss_valid.shape != actions.shape[:2]:
            raise ValueError("action_loss_valid must match action [B,H]")
        action_loss_valid = action_loss_valid.to(device=actions.device, dtype=torch.bool)
        prefix_mask = training_prefix_mask(action_loss_valid, self.rtc_training_max_delay,
                                           self.training, rtc_prefix_lengths)
        suffix_loss_valid = action_loss_valid & ~prefix_mask
        # DiT mixes temporal tokens: remove invalid target values BEFORE adding
        # noise, so masked targets cannot influence predictions at valid times.
        actions = torch.where(action_loss_valid[..., None], actions, torch.zeros_like(actions))
        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        noisy_trajectory = torch.where(prefix_mask[..., None], actions, noisy_trajectory)
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        state_features = self._resolve_state_features(state, state_features, vl_embs.shape[0])
        context_length = self.future_tokens.num_embeddings + (0 if state_features is None else state_features.shape[1])
        action_times, dit_times = token_timesteps(t_discretized, prefix_mask, self.num_timestep_buckets, context_length)
        action_features = self.action_encoder(noisy_trajectory, action_times)


        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
            if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            timestep=dit_times,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        flow_loss_per_sample = masked_temporal_mean(((pred_actions - velocity) ** 2).mean(dim=-1), suffix_loss_valid)
        loss_components = {"action_flow_loss": flow_loss_per_sample}
        action_loss_per_sample = flow_loss_per_sample

        if self.rotation_loss_enabled:
            # The flow runs from noise at t=0 to clean action at t=1. Recover
            # the clean-action estimate at this sampled t before measuring the
            # physical rotation error.
            predicted_clean_action = noisy_trajectory + (1.0 - t) * pred_actions
            predicted_physical = self._denormalize_action_for_geometry(predicted_clean_action)
            target_physical = self._denormalize_action_for_geometry(actions)
            start = self.rotation_start_dim
            stop = start + self.rotation_dim
            rotation_loss_per_sample, rotation_error_deg_per_sample = so3_geodesic_auxiliary_loss(
                predicted_physical[..., start:stop],
                target_physical[..., start:stop],
                action_loss_valid=suffix_loss_valid,
            )
            action_loss_per_sample = (
                action_loss_per_sample + self.rotation_loss_weight * rotation_loss_per_sample
            )
            loss_components["action_rotation_loss"] = rotation_loss_per_sample
            loss_components["action_rotation_error_deg"] = rotation_error_deg_per_sample

        loss_components["action_loss"] = action_loss_per_sample
        if reduction == "none":
            reduced_components = loss_components
        elif reduction == "mean":
            reduced_components = {name: value.mean() for name, value in loss_components.items()}
        else:
            raise ValueError(f"Unsupported action loss reduction: {reduction}")
        if return_loss_components:
            return reduced_components
        return reduced_components["action_loss"]

    @torch.no_grad()
    def predict_action(self, vl_embs: torch.Tensor, state: torch.Tensor = None, state_features: torch.Tensor = None,
                       generator=None, return_initial_noise=False,
                       rtc_action_prefix=None, rtc_prefix_lengths=None) -> torch.Tensor:
        """Sample a complete chunk, clamping an optional normalized [B,K,D] prefix.

        Prefix values must use the same action normalization as training. The
        caller owns trajectory/time alignment; this method does not manage an
        execution queue or convert physical joint angles to normalized values.
        """
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
            generator=generator,
        )
        initial_noise = actions
        prefix, prefix_mask = prepare_inference_prefix(
            rtc_action_prefix, rtc_prefix_lengths, actions, self.rtc_training_max_delay)
        if prefix is not None:
            actions = torch.where(prefix_mask[..., None], prefix, actions)

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        
        state_features = self._resolve_state_features(state, state_features, batch_size)

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            context_length = self.future_tokens.num_embeddings + (0 if state_features is None else state_features.shape[1])
            action_times, dit_times = token_timesteps(timesteps_tensor, prefix_mask, self.num_timestep_buckets, context_length)
            action_features = self.action_encoder(actions, action_times)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
                if state_features is not None else torch.cat((future_tokens, action_features), dim=1)


            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=dit_times,
            )
            pred = self.action_decoder(model_output)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
            if prefix is not None:
                actions = torch.where(prefix_mask[..., None], prefix, actions)
        return (actions, initial_noise) if return_initial_noise else actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.
    
    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(
        full_config=config
    )


if __name__ == "__main__":
    # TODO make each backbone.py can be debug independently

    pass
