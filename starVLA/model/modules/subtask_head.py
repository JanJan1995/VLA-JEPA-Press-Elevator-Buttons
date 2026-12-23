"""Auxiliary stage classifier sharing, but never owning, the policy state encoder."""
import torch
from torch import nn


class StateAwareSubtaskHead(nn.Module):
    def __init__(self, qwen_dim, state_dim, hidden_dim=512, num_classes=3):
        super().__init__()
        self.qwen_norm = nn.LayerNorm(qwen_dim)
        self.state_norm = nn.LayerNorm(state_dim)
        self.classifier = nn.Sequential(nn.Linear(qwen_dim + state_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_classes))

    def forward(self, qwen_hidden, state_features):
        if state_features is None:
            raise ValueError("State-aware subtask readout requires current state features")
        if state_features.ndim == 3 and state_features.shape[1] == 1:
            state_features = state_features[:, 0]
        if qwen_hidden.ndim != 2 or qwen_hidden.shape[-1] != self.qwen_norm.normalized_shape[0]:
            raise ValueError("Subtask Qwen hidden shape is invalid")
        if state_features.shape != (qwen_hidden.shape[0], self.state_norm.normalized_shape[0]):
            raise ValueError("Subtask state features must match [B,state_feature_dim]")
        if not torch.isfinite(qwen_hidden).all() or not torch.isfinite(state_features).all():
            raise ValueError("Subtask features must be finite")
        qwen_hidden = qwen_hidden.to(dtype=self.qwen_norm.weight.dtype)
        state_features = state_features.to(device=qwen_hidden.device, dtype=self.state_norm.weight.dtype)
        combined = torch.cat((self.qwen_norm(qwen_hidden), self.state_norm(state_features)), dim=-1)
        return self.classifier(combined)
