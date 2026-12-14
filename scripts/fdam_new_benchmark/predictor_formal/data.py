"""Formal data boundary: Test values are decoded only after a test claim starts."""

from __future__ import annotations

from datetime import datetime

from scripts.fdam_new_benchmark.stage_a.audit import (
    ROOT, add_steps, canonicalize_kdd18_timestamps, frequency_kind,
    sha256_if_readable, step_index,
)
from scripts.fdam_new_benchmark.stage_a.tsf import read_tsf
from scripts.fdam_new_benchmark.stage_b.data import (
    SplitGeometry, _metadata_rows, _numeric_prefix, load_train_validation,
)


class TestWindows:
    """Forecast targets begin at val_end and end within the aligned series."""

    def __init__(self, values, geometry: SplitGeometry):
        self.values = values
        self.geometry = geometry
        self.starts = range(geometry.val_end, geometry.total - geometry.horizon + 1)
        if not self.starts:
            raise RuntimeError("empty Test window geometry")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        import torch
        start = self.starts[index]
        g = self.geometry
        x = self.values[start - g.lookback:start]
        y = self.values[start:start + g.horizon]
        if x.shape != (g.lookback, self.values.shape[1]) or y.shape != (g.horizon, self.values.shape[1]):
            raise RuntimeError("Test window shape or boundary failure")
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def load_test_after_claim(row: dict, alignment: dict, lookback: int, horizon: int,
                          *, claim_status: str):
    """Only a TEST_RUNNING claim permits numeric Test decoding."""
    if claim_status != "TEST_RUNNING":
        raise RuntimeError("TEST_CLAIM_REQUIRED_BEFORE_TEST_DATA_ACCESS")
    import numpy as np

    path = ROOT / row["formal_source_file"]
    digest = sha256_if_readable(path)
    if (alignment.get("status") != "PASS" or digest is None or
            digest != row["formal_source_sha256"] or digest != alignment.get("source_sha256")):
        raise RuntimeError("frozen Stage-A source SHA/PASS binding required")
    header, _ = read_tsf(path)
    kind = frequency_kind(header.frequency)
    if kind != row["frequency"]:
        raise RuntimeError("frozen Stage-A frequency drift")
    metadata, positions = _metadata_rows(path, header.attributes)
    metadata, phase = canonicalize_kdd18_timestamps(row, header, metadata)
    if row["dataset_id"] == "KDD18":
        keys = ("timestamp_canonicalization_applied", "timestamp_canonicalization_policy",
                "original_phase_counts", "canonical_phase", "num_timestamps_metadata_adjusted",
                "max_metadata_adjustment_seconds", "observation_values_modified",
                "imputation_applied", "timezone_conversion_applied")
        if phase is None or any(phase[key] != alignment.get(key) for key in keys):
            raise RuntimeError("KDD18 frozen timestamp canonicalization drift")
    total = int(alignment["aligned_length"])
    channels = int(alignment["aligned_channel_count"])
    if len(metadata) != channels or len(positions) != channels:
        raise RuntimeError("aligned channel count drift")
    first = datetime.fromisoformat(alignment["aligned_start"])
    last = datetime.fromisoformat(alignment["aligned_end"])
    if add_steps(first, kind, total - 1) != last:
        raise RuntimeError("aligned timestamp endpoint drift")
    offsets = [step_index(item.start, first, kind) for item in metadata]
    if any(offset < 0 for offset in offsets):
        raise RuntimeError("negative source offset")
    geometry = SplitGeometry.make(total, lookback, horizon)
    values = _numeric_prefix(path, positions, offsets, total, channels)
    train = values[:geometry.train_end]
    mean = train.mean(axis=0, dtype=np.float64)
    std = train.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    normalized = ((values.astype(np.float64) - mean) / std).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise RuntimeError("nonfinite standardized Test values")
    return TestWindows(normalized, geometry)


__all__ = ["load_train_validation", "load_test_after_claim", "TestWindows"]
