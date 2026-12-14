"""Unchanged simple residual Linear correction, isolated in the v3 namespace."""

from typing import Tuple

import torch
from torch import nn

from .linear_experts import TemporalLinear


class ResidualLinearBranch(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int, individual: bool) -> None:
        super().__init__()
        self.linear = TemporalLinear(seq_len, pred_len, channels, individual)

    def forward(self, x_res: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_res.ndim != 3:
            raise ValueError(f"expected X_res [B,L,C], got {tuple(x_res.shape)}")
        mu_res = x_res.mean(dim=1, keepdim=True)
        z_res = x_res - mu_res
        y_res = self.linear(z_res) + mu_res
        return y_res, mu_res, z_res
