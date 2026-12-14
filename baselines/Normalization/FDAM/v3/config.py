"""Scientific configuration for the causal FDAM-v3 C1/C2 controls."""

from dataclasses import dataclass


C1_LOW_REFERENCE_COMPACT = "C1_LOW_REFERENCE_COMPACT"
C2_REFERENCE_AWARE_CNN = "C2_REFERENCE_AWARE_CNN"
VALID_MODEL_VARIANTS = frozenset({C1_LOW_REFERENCE_COMPACT, C2_REFERENCE_AWARE_CNN})


@dataclass(frozen=True)
class FDAMV3Config:
    """Shape and model-identity choices for the frozen v3 comparison."""

    seq_len: int = 336
    pred_len: int = 96
    enc_in: int = 7
    moving_avg: int = 25
    num_experts: int = 6
    individual: bool = False
    model_variant: str = C2_REFERENCE_AWARE_CNN
    gate_hidden_channels: int = 8
    gate_kernel_size: int = 3
    gate_pool_bins: int = 4

    def __post_init__(self) -> None:
        for name in ("seq_len", "pred_len", "enc_in"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.moving_avg != 25:
            raise ValueError("FDAM-v3 freezes project-matched MA25")
        if self.num_experts != 6:
            raise ValueError("FDAM-v3 requires exactly six experts")
        if self.individual is not False:
            raise ValueError("FDAM-v3 freezes individual=False")
        if self.model_variant not in VALID_MODEL_VARIANTS:
            raise ValueError(f"unknown FDAM-v3 model variant: {self.model_variant}")
        if (self.gate_hidden_channels, self.gate_kernel_size, self.gate_pool_bins) != (8, 3, 4):
            raise ValueError("FDAM-v3 freezes hidden=8, kernel=3, pool_bins=4")

    @property
    def channels(self) -> int:
        return self.enc_in
