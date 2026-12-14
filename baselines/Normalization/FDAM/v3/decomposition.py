"""Isolated v3 copy of the project-matched MA25 decomposition."""

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


class MovingAverageDecomposition(nn.Module):
    """Return replicate-padded moving average and residual, both ``[B,L,C]``."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.kernel_size = kernel_size

    def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_raw.ndim != 3:
            raise ValueError(f"expected X_raw [B,L,C], got {tuple(x_raw.shape)}")
        x_channels = x_raw.permute(0, 2, 1)
        left = self.kernel_size // 2
        right = self.kernel_size - left - 1
        padded = F.pad(x_channels, (left, right), mode="replicate")
        x_low = F.avg_pool1d(padded, kernel_size=self.kernel_size, stride=1)
        x_low = x_low.permute(0, 2, 1)
        return x_low, x_raw - x_low
