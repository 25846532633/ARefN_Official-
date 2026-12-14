"""Bind ARefN history tensors and configuration to official PatchTST."""
from types import SimpleNamespace

from torch import Tensor

from ._vendor.patchtst.models.PatchTST import Model as OfficialPatchTST


# These options are read from the settings object by the pinned upstream Model.
_MODEL_SETTINGS = (
    "e_layers", "n_heads", "d_model", "d_ff", "dropout", "fc_dropout",
    "head_dropout", "individual", "patch_len", "stride", "padding_patch",
    "decomposition", "kernel_size",
)


class PatchTSTAdapter(OfficialPatchTST):
    """Keep the official module hierarchy and adapt the ARefN call boundary."""

    def __init__(self, *, enc_in: int, seq_len: int, pred_len: int, **settings):
        config = SimpleNamespace(
            enc_in=enc_in, seq_len=seq_len, pred_len=pred_len,
            revin=False, affine=False, subtract_last=False,
            **{key: settings.pop(key) for key in _MODEL_SETTINGS},
        )
        if config.decomposition:
            raise ValueError("ARefN applies its own decomposition before PatchTST")
        super().__init__(config, **settings)

    def forward(self, history: Tensor, *_runner_context) -> Tensor:
        """Consume only the ARefN history in [batch, time, channel] order."""
        return super().forward(history)
