"""FDAM-v3: X_low references with causal per-sample CNN routing."""

from .config import FDAMV3Config
from .model import FDAMV3

__all__ = ["FDAMV3", "FDAMV3Config"]
