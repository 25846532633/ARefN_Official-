"""Six independent DLinear-style temporal Linear experts."""

from typing import Sequence, Tuple

import torch
from torch import nn


class TemporalLinear(nn.Module):
    """Apply ``Linear(L,H)`` per channel with shared temporal parameters."""

    def __init__(self, seq_len: int, pred_len: int, channels: int, individual: bool) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.individual = individual
        if individual:
            self.linears = nn.ModuleList(nn.Linear(seq_len, pred_len) for _ in range(channels))
            self.linear = None
        else:
            self.linear = nn.Linear(seq_len, pred_len)
            self.linears = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.channels):
            raise ValueError(
                f"expected [B,{self.seq_len},{self.channels}], got {tuple(x.shape)}"
            )
        x_channels = x.permute(0, 2, 1)
        if self.individual:
            assert self.linears is not None
            prediction = torch.stack(
                [layer(x_channels[:, channel, :]) for channel, layer in enumerate(self.linears)],
                dim=1,
            )
        else:
            assert self.linear is not None
            prediction = self.linear(x_channels)
        return prediction.permute(0, 2, 1)


class SixIndependentLinearExperts(nn.Module):
    """Own six separately instantiated temporal Linear modules in A0--A5 order."""

    def __init__(
        self, seq_len: int, pred_len: int, channels: int, individual: bool, num_experts: int
    ) -> None:
        super().__init__()
        if num_experts != 6:
            raise ValueError("FDAM-v3 requires exactly six independent experts")
        self.experts = nn.ModuleList(
            TemporalLinear(seq_len, pred_len, channels, individual)
            for _ in range(num_experts)
        )

    def forward(self, centered_views: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        if len(centered_views) != len(self.experts):
            raise ValueError(f"expected {len(self.experts)} centered views")
        return tuple(expert(view) for expert, view in zip(self.experts, centered_views))
