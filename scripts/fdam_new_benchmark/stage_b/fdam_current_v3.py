"""New Benchmark shape-generalized copy of the Stage-2D low-input model.

Only the lookback contract and PatchTST seq_len differ from the bound
Stage-2D source. Stage-B binds the V3 variant exclusively in models.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from baselines.Normalization.FDAM.v3.decomposition import MovingAverageDecomposition
from baselines.Normalization.FDAM.v3.references import StatisticalReferenceBank, center_views
from baselines.Normalization.FDAM.v3.residual_branch import ResidualLinearBranch
from arefn_patchtst.adapter import PatchTSTAdapter


G0 = "G0_LOW_SHARED_PATCHTST"
COMPACT = "COMPACT_LOW_SHARED_PATCHTST"
V3 = "V3_LOW_SHARED_PATCHTST"
VARIANTS = (G0, COMPACT, V3)

PATCHTST_CONFIG: Dict[str, Any] = {
    "seq_len": 336,
    "e_layers": 3,
    "n_heads": 16,
    "d_model": 128,
    "d_ff": 256,
    "dropout": 0.2,
    "fc_dropout": 0.2,
    "head_dropout": 0.0,
    "patch_len": 16,
    "stride": 8,
    "individual": False,
    "padding_patch": "end",
    "decomposition": False,
    "kernel_size": 25,
    "max_seq_len": 1024,
    "d_k": None,
    "d_v": None,
    "norm": "BatchNorm",
    "attn_dropout": 0.0,
    "act": "gelu",
    "key_padding_mask": "auto",
    "padding_var": None,
    "attn_mask": None,
    "res_attention": True,
    "pre_norm": False,
    "store_attn": False,
    "pe": "zeros",
    "learn_pe": True,
    "pretrain_head": False,
    "head_type": "flatten",
    "internal_revin": False,
}


@dataclass(frozen=True)
class LowSharedPatchTSTConfig:
    variant: str
    pred_len: int
    enc_in: int
    seq_len: int = 336
    moving_avg: int = 25
    num_references: int = 6
    individual: bool = False

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"UNKNOWN_VARIANT:{self.variant}")
        if self.seq_len not in (120, 240, 336) or self.moving_avg != 25:
            raise ValueError("FROZEN_LOOKBACK_OR_MA_MISMATCH")
        if self.num_references != 6 or self.individual is not False:
            raise ValueError("FROZEN_REFERENCE_OR_INDIVIDUAL_MISMATCH")
        if self.pred_len <= 0 or self.enc_in <= 0:
            raise ValueError("INVALID_PRED_LEN_OR_CHANNELS")


class TemporalGate(nn.Module):
    """Per-sample, per-variable temporal CNN Gate."""

    def __init__(self, input_channels: int, pool_bins: int) -> None:
        super().__init__()
        if input_channels not in (1, 6) or pool_bins not in (1, 4):
            raise ValueError("INVALID_GATE_SHAPE_IDENTITY")
        self.input_channels = input_channels
        self.pool_bins = pool_bins
        self.conv = nn.Conv1d(input_channels, 8, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.pool = nn.AdaptiveAvgPool1d(pool_bins)
        self.flatten = nn.Flatten(start_dim=1)
        self.head = nn.Linear(8 * pool_bins, 6)

    def _route(self, traces: torch.Tensor, batch: int, channels: int) -> Tuple[torch.Tensor, torch.Tensor]:
        expected = (batch * channels, self.input_channels)
        if traces.ndim != 3 or traces.shape[:2] != expected:
            raise ValueError(f"GATE_INPUT_SHAPE_MISMATCH:{tuple(traces.shape)}:{expected}")
        logits = self.head(self.flatten(self.pool(self.activation(self.conv(traces)))))
        logits = logits.reshape(batch, channels, 6)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NONFINITE_GATE_LOGITS")
        return F.softmax(logits, dim=-1), logits

    def forward_low(self, x_low: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, length, channels = x_low.shape
        traces = x_low.permute(0, 2, 1).reshape(batch * channels, 1, length)
        return self._route(traces, batch, channels)

    def forward_references(self, centered: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(centered) != 6 or any(item.shape != centered[0].shape for item in centered):
            raise ValueError("REFERENCE_GATE_REQUIRES_SIX_MATCHED_CANDIDATES")
        batch, length, channels = centered[0].shape
        traces = torch.stack(tuple(centered), dim=-1).permute(0, 2, 3, 1)
        traces = traces.reshape(batch * channels, 6, length)
        return self._route(traces, batch, channels)


class LowSharedPatchTST(nn.Module):
    """One adaptive center, one PatchTST call, one shared residual branch."""

    def __init__(self, config: LowSharedPatchTSTConfig) -> None:
        super().__init__()
        self.config = config
        self.decomposition = MovingAverageDecomposition(config.moving_avg)
        self.reference_bank = StatisticalReferenceBank()

        # Construct non-Gate trainable modules before the variant Gate.  With a
        # common seed this gives paired initial values, but every Cell owns an
        # independent module instance and trains its own parameters.
        args = {
            key: value for key, value in PATCHTST_CONFIG.items()
            if key != "internal_revin"
        }
        args.update({"seq_len": config.seq_len, "enc_in": config.enc_in,
                     "pred_len": config.pred_len})
        self.patchtst = PatchTSTAdapter(**args)
        self.residual_branch = ResidualLinearBranch(
            config.seq_len, config.pred_len, config.enc_in, config.individual
        )
        if config.variant == G0:
            self.gate = TemporalGate(input_channels=1, pool_bins=1)
        elif config.variant == COMPACT:
            self.gate = TemporalGate(input_channels=1, pool_bins=4)
        else:
            self.gate = TemporalGate(input_channels=6, pool_bins=4)
        self.patchtst_forward_calls = 0

    def forward(
        self, x_raw: torch.Tensor, return_components: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if x_raw.ndim != 3 or x_raw.shape[1:] != (self.config.seq_len, self.config.enc_in):
            raise ValueError(f"INPUT_SHAPE_MISMATCH:{tuple(x_raw.shape)}")
        if not x_raw.is_floating_point() or not torch.isfinite(x_raw).all():
            raise FloatingPointError("NONFINITE_OR_NONFLOAT_INPUT")

        x_low, x_res = self.decomposition(x_raw)
        references = self.reference_bank(x_low)
        centered = center_views(x_low, references)
        if self.config.variant == V3:
            weights, logits = self.gate.forward_references(centered)
            gate_input_channels = 6
        else:
            weights, logits = self.gate.forward_low(x_low)
            gate_input_channels = 1

        reference_stack = torch.stack(references, dim=-1)  # [B,1,C,6]
        mu_adaptive = (reference_stack * weights.unsqueeze(1)).sum(dim=-1)  # [B,1,C]
        centered_adaptive = x_low - mu_adaptive
        self.patchtst_forward_calls += 1
        y_base = self.patchtst(centered_adaptive, None, 0, 0, self.training) + mu_adaptive
        y_res, mu_res, z_res = self.residual_branch(x_res)
        prediction = y_base + y_res
        expected = (x_raw.shape[0], self.config.pred_len, self.config.enc_in)
        if prediction.shape != expected or not torch.isfinite(prediction).all():
            raise RuntimeError(f"OUTPUT_CONTRACT_FAILED:{tuple(prediction.shape)}:{expected}")
        if not return_components:
            return prediction
        return prediction, {
            "x_low": x_low,
            "x_res": x_res,
            "references": reference_stack,
            "centered_candidates": torch.stack(centered, dim=-1),
            "weights": weights,
            "gate_logits": logits,
            "gate_input_channels": torch.tensor(gate_input_channels, device=x_raw.device),
            "mu_adaptive": mu_adaptive,
            "centered_adaptive": centered_adaptive,
            "y_base": y_base,
            "mu_res": mu_res,
            "z_res": z_res,
            "y_res": y_res,
        }


class LowSharedPatchTSTAdapter(nn.Module):
    """Stable checkpoint boundary matching the Normalization Runner's `model` submodule."""

    def __init__(self, variant: str, pred_len: int, enc_in: int) -> None:
        super().__init__()
        self.model = LowSharedPatchTST(
            LowSharedPatchTSTConfig(variant=variant, pred_len=pred_len, enc_in=enc_in)
        )

    def forward(self, x_raw: torch.Tensor, return_components: bool = False):
        return self.model(x_raw, return_components=return_components)
