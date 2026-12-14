"""Per-sample, per-channel causal routing Gates for FDAM-v3 C1/C2."""

from typing import Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class _TemporalCNNGate(nn.Module):
    """Shared implementation with an explicit temporal convolution axis."""

    def __init__(self, input_channels: int, num_experts: int = 6) -> None:
        super().__init__()
        if input_channels not in (1, 6) or num_experts != 6:
            raise ValueError("FDAM-v3 Gates require input_channels in {1,6} and K=6")
        self.input_channels = input_channels
        self.num_experts = num_experts
        self.conv = nn.Conv1d(input_channels, 8, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.flatten = nn.Flatten(start_dim=1)
        self.head = nn.Linear(32, num_experts)

    def _route(self, traces: torch.Tensor, batch: int, channels: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if traces.ndim != 3 or traces.shape[0] != batch * channels:
            raise ValueError("Gate CNN input must have shape [B*C,input_channels,L]")
        if traces.shape[1] != self.input_channels:
            raise ValueError("Gate CNN input channel mismatch")
        features = self.flatten(self.pool(self.activation(self.conv(traces))))
        logits = self.head(features).reshape(batch, channels, self.num_experts)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NONFINITE_GATE_LOGITS")
        weights = F.softmax(logits, dim=-1)
        return weights, logits


class LowReferenceCompactCNNGate(_TemporalCNNGate):
    """C1: original Compact Gate routed independently from each X_low trace."""

    def __init__(self, num_experts: int = 6) -> None:
        super().__init__(input_channels=1, num_experts=num_experts)

    def forward(self, x_low: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_low.ndim != 3:
            raise ValueError("C1 Gate expects X_low [B,L,C]")
        batch, length, channels = x_low.shape
        traces = x_low.permute(0, 2, 1).reshape(batch * channels, 1, length)
        return self._route(traces, batch, channels)


class ReferenceAwareCNNGate(_TemporalCNNGate):
    """C2: route each sample/channel from its six centered temporal candidates."""

    def __init__(self, num_experts: int = 6) -> None:
        super().__init__(input_channels=6, num_experts=num_experts)

    def forward(self, centered_views: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(centered_views) != self.num_experts:
            raise ValueError("C2 Gate requires exactly six centered candidates")
        shape = centered_views[0].shape
        if len(shape) != 3:
            raise ValueError("C2 centered candidates must have shape [B,L,C]")
        if any(candidate.shape != shape for candidate in centered_views):
            raise ValueError("C2 centered candidate shapes must match")
        if any(not torch.isfinite(candidate).all() for candidate in centered_views):
            raise FloatingPointError("NONFINITE_CENTERED_CANDIDATE")
        batch, length, channels = shape
        stacked = torch.stack(tuple(centered_views), dim=-1)
        traces = stacked.permute(0, 2, 3, 1).reshape(batch * channels, 6, length)
        return self._route(traces, batch, channels)
