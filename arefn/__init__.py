"""Public model entry point for the frozen ARefN architecture."""

from experiments_records.fdam_scale_only_exploratory_v1.architecture import ScaleOnlyFDAM
from scripts.fdam_new_benchmark.stage_b.fdam_current_v3 import LowSharedPatchTSTConfig, V3


def build_arefn(horizon: int, channels: int) -> ScaleOnlyFDAM:
    """Transform a standardized [batch, 336, channels] history into a forecast."""
    return ScaleOnlyFDAM(LowSharedPatchTSTConfig(V3, horizon, channels, 336))
