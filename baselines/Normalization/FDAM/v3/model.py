"""FDAM-v3 C1/C2 composition with sample-independent causal routing."""

from typing import Dict, Tuple, Union

import torch
from torch import nn

from .config import C1_LOW_REFERENCE_COMPACT, FDAMV3Config
from .decomposition import MovingAverageDecomposition
from .linear_experts import SixIndependentLinearExperts
from .references import StatisticalReferenceBank, center_views, restore_predictions
from .residual_branch import ResidualLinearBranch
from .statistics_gate import LowReferenceCompactCNNGate, ReferenceAwareCNNGate


class FDAMV3(nn.Module):
    """Low-frequency reference MoE with per-sample/per-channel routing."""

    def __init__(self, config: FDAMV3Config) -> None:
        super().__init__()
        self.config = config
        self.decomposition = MovingAverageDecomposition(config.moving_avg)
        self.reference_bank = StatisticalReferenceBank()
        self.experts = SixIndependentLinearExperts(
            config.seq_len, config.pred_len, config.channels, config.individual, config.num_experts
        )
        # Non-Gate trainable modules precede the variant Gate. Re-seeding before
        # each construction therefore gives C1/C2 identical non-Gate initialization.
        self.residual_branch = ResidualLinearBranch(
            config.seq_len, config.pred_len, config.channels, config.individual
        )
        if config.model_variant == C1_LOW_REFERENCE_COMPACT:
            self.gate = LowReferenceCompactCNNGate(config.num_experts)
        else:
            self.gate = ReferenceAwareCNNGate(config.num_experts)

    def forward(
        self, x_raw: torch.Tensor, return_components: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Map standardized model input ``[B,L,C]`` to ``[B,H,C]``."""

        self._validate_input(x_raw)
        x_low, x_res = self.decomposition(x_raw)
        references = self.reference_bank(x_low)
        centered_candidates = center_views(x_low, references)
        centered_predictions = self.experts(centered_candidates)
        restored_predictions = restore_predictions(centered_predictions, references)

        if self.config.model_variant == C1_LOW_REFERENCE_COMPACT:
            weights, logits = self.gate(x_low)
            gate_input_channels = 1
        else:
            weights, logits = self.gate(centered_candidates)
            gate_input_channels = 6
        expert_stack = torch.stack(restored_predictions, dim=-1)
        y_base = (expert_stack * weights.unsqueeze(1)).sum(dim=-1)

        y_res, mu_res, z_res = self.residual_branch(x_res)
        y_hat = y_base + y_res
        if not return_components:
            return y_hat
        components = {
            "x_low": x_low,
            "x_res": x_res,
            "references": torch.stack(references, dim=-1),
            "centered_views": torch.stack(centered_candidates, dim=-1),
            "centered_expert_predictions": torch.stack(centered_predictions, dim=-1),
            "expert_predictions": expert_stack,
            "weights": weights,
            "gate_logits": logits,
            "gate_input_channels": torch.tensor(gate_input_channels, device=x_raw.device),
            "y_base": y_base,
            "mu_res": mu_res,
            "z_res": z_res,
            "y_res": y_res,
        }
        return y_hat, components

    def _validate_input(self, x_raw: torch.Tensor) -> None:
        if x_raw.ndim != 3:
            raise ValueError(f"expected X_raw [B,L,C], got {tuple(x_raw.shape)}")
        if x_raw.shape[1:] != (self.config.seq_len, self.config.channels):
            raise ValueError(
                f"expected [B,{self.config.seq_len},{self.config.channels}], got {tuple(x_raw.shape)}"
            )
        if not x_raw.is_floating_point():
            raise TypeError("FDAM-v3 requires floating-point model input")
        if not torch.isfinite(x_raw).all():
            raise FloatingPointError("NONFINITE_X_RAW")
