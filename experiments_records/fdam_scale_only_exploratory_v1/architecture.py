"""A parameter-free wrapper around the ONE original PatchTST.

The complete A0 FDAM.forward is inherited: MA25, reference views, direct
Softmax routing, reference restoration and residual fusion are unchanged.
"""
import torch
from torch import nn
from scripts.fdam_new_benchmark.stage_b.fdam_current_v3 import LowSharedPatchTST

SCALE_FLOOR = 1e-5


def historical_scale(centered):
    # [B,L,C] -> [B,1,C]. No subtraction from the predictor input here.
    # Population variance is translation invariant, so this equals std(low).
    # Clamp VARIANCE before sqrt: finite derivative at constant histories.
    variance = centered.var(dim=1, keepdim=True, correction=0)
    scale = variance.clamp_min(SCALE_FLOOR ** 2).sqrt()
    if not torch.isfinite(scale).all():
        raise FloatingPointError('NONFINITE_HISTORY_SCALE')
    return scale


class MainScaleAdapter(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone  # existing module, no second constructor/RNG draw

    def forward(self, centered, *args, **kwargs):
        scale = historical_scale(centered)
        normalized = centered / scale
        if not torch.isfinite(normalized).all():
            raise FloatingPointError('NONFINITE_SCALE_NORMALIZED_INPUT')
        prediction = self.backbone(normalized, *args, **kwargs)
        restored = prediction * scale  # same positive denominator exactly once
        if not torch.isfinite(restored).all():
            raise FloatingPointError('NONFINITE_SCALE_RESTORED_MAIN')
        return restored


class ScaleOnlyFDAM(LowSharedPatchTST):
    def __init__(self, config):
        super().__init__(config)
        self.patchtst = MainScaleAdapter(self.patchtst)
        # No forward override; A0 restores mu AFTER the adapter and adds the
        # original unscaled residual. No additional instance mean or affine.
