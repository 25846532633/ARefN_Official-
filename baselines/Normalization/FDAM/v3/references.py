"""Six fixed statistical reference operators applied to X_low."""

from typing import Tuple

import torch
from torch import nn


REFERENCE_NAMES: Tuple[str, ...] = (
    "no_shift",
    "all_mean",
    "recent96",
    "recent48",
    "recent24",
    "last_value",
)
RECENT_WINDOWS = {"recent96": 96, "recent48": 48, "recent24": 24}


class StatisticalReferenceBank(nn.Module):
    """Compute A0--A5 from ``X_low`` as references shaped ``[B,1,C]``."""

    names = REFERENCE_NAMES

    def forward(self, x_low: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if x_low.ndim != 3:
            raise ValueError(f"expected X_low [B,L,C], got {tuple(x_low.shape)}")
        length = x_low.shape[1]
        references = []
        for name in self.names:
            if name == "no_shift":
                # Mathematical identity A0(X_low) = 0, never an implicit passthrough.
                mu = x_low.new_zeros((x_low.shape[0], 1, x_low.shape[2]))
            elif name == "all_mean":
                mu = x_low.mean(dim=1, keepdim=True)
            elif name in RECENT_WINDOWS:
                width = min(RECENT_WINDOWS[name], length)
                mu = x_low[:, -width:, :].mean(dim=1, keepdim=True)
            elif name == "last_value":
                mu = x_low[:, -1:, :]
            else:
                raise RuntimeError(f"unsupported reference operator: {name}")
            references.append(mu)
        return tuple(references)


def center_views(
    x_low: torch.Tensor, references: Tuple[torch.Tensor, ...]
) -> Tuple[torch.Tensor, ...]:
    """Return the fixed slot mapping ``Z_k = X_low - mu_k``."""

    if len(references) != len(REFERENCE_NAMES):
        raise ValueError(f"expected {len(REFERENCE_NAMES)} references")
    return tuple(x_low - mu for mu in references)


def restore_predictions(
    centered_predictions: Tuple[torch.Tensor, ...],
    references: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, ...]:
    if len(centered_predictions) != len(references):
        raise ValueError("prediction/reference count mismatch")
    return tuple(prediction + mu for prediction, mu in zip(centered_predictions, references))
