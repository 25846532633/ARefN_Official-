"""Stage-B Train/Validation adapter. Test targets are never decoded."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from scripts.fdam_new_benchmark.stage_a.audit import (
    ROOT, add_steps, canonicalize_kdd18_timestamps, frequency_kind,
    sha256_if_readable, step_index,
)
from scripts.fdam_new_benchmark.stage_a.tsf import Series, _decode_line, parse_timestamp, read_tsf


@dataclass(frozen=True)
class SplitGeometry:
    total: int
    train_end: int
    val_end: int
    lookback: int
    horizon: int

    @classmethod
    def make(cls, total: int, lookback: int, horizon: int) -> "SplitGeometry":
        if min(total, lookback, horizon) <= 0:
            raise ValueError("positive length, lookback, and horizon required")
        return cls(total, total * 70 // 100, total * 80 // 100, lookback, horizon)

    def target_starts(self, mode: str) -> range:
        if mode == "train":
            return range(self.lookback, self.train_end - self.horizon + 1)
        if mode == "validation":
            return range(self.train_end, self.val_end - self.horizon + 1)
        raise ValueError("Stage-B Development permits Train and Validation only")


class TrainValidationWindows:
    def __init__(self, normalized_prefix, geometry: SplitGeometry, mode: str):
        self.values = normalized_prefix
        self.geometry = geometry
        self.mode = mode
        self.starts = geometry.target_starts(mode)
        if self.values.shape[0] != geometry.val_end or not self.starts:
            raise RuntimeError("invalid Train/Validation window geometry")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int):
        import torch
        target_start = self.starts[index]
        g = self.geometry
        x = self.values[target_start - g.lookback:target_start]
        y = self.values[target_start:target_start + g.horizon]
        if x.shape != (g.lookback, self.values.shape[1]) or y.shape != (g.horizon, self.values.shape[1]):
            raise RuntimeError("window shape or split boundary failure")
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def _metadata_rows(path: Path, attributes: tuple[tuple[str, str], ...]):
    """Read row metadata and byte offsets without decoding observation tokens."""
    names = [name for name, _ in attributes]
    date_name = next((name for name, kind in attributes if kind == "date"), None)
    string_name = next((name for name, kind in attributes if kind == "string"), names[0])
    positions = []
    metadata = []
    with path.open("rb") as handle:
        while True:
            raw = handle.readline()
            if not raw:
                raise ValueError("TSF @data missing")
            if raw.strip().lower() == b"@data":
                break
        while True:
            position = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if not raw.strip() or raw.lstrip().startswith(b"#"):
                continue
            split_row = raw.rsplit(b":", 1)
            if len(split_row) != 2:
                raise ValueError("TSF row values separator missing")
            parts = split_row[0].split(b":", len(names) - 1)
            if len(parts) != len(names):
                raise ValueError("TSF row metadata field count mismatch")
            attrs = {name: _decode_line(value).strip() for name, value in zip(names, parts)}
            start = parse_timestamp(attrs[date_name]) if date_name else None
            metadata.append(Series(attrs[string_name], start, (), attrs))
            positions.append(position)
    return metadata, positions


def _numeric_prefix(path: Path, positions: list[int], offsets: list[int], length: int,
                    channels: int):
    import numpy as np
    values = np.empty((length, channels), dtype=np.float32)
    with path.open("rb") as handle:
        for channel, (position, offset) in enumerate(zip(positions, offsets)):
            handle.seek(position)
            raw = handle.readline()
            fields = raw.rsplit(b":", 1)
            if len(fields) != 2:
                raise ValueError("TSF row field count changed")
            tokens = fields[-1].rstrip(b"\r\n")
            cursor = 0
            for index in range(offset + length):
                separator = tokens.find(b",", cursor)
                end = len(tokens) if separator < 0 else separator
                if index >= offset:
                    token = tokens[cursor:end].strip()
                    if token == b"?":
                        raise ValueError("missing value in accepted Train/Validation prefix")
                    try:
                        number = float(token)
                    except ValueError as exc:
                        raise ValueError("invalid numeric value in Train/Validation prefix") from exc
                    if not math.isfinite(number):
                        raise ValueError("nonfinite Train/Validation value")
                    values[index - offset, channel] = number
                if separator < 0 and index != offset + length - 1:
                    raise ValueError("series shorter than aligned Train/Validation prefix")
                cursor = separator + 1
    return values


def load_train_validation(row: dict, alignment: dict, lookback: int, horizon: int,
                          project_root: Path = ROOT):
    """Load only aligned Train/Validation numeric prefixes; never construct Test windows."""
    import numpy as np
    path = project_root / row["formal_source_file"]
    digest = sha256_if_readable(path)
    if (alignment.get("status") != "PASS" or digest is None or
            digest != row["formal_source_sha256"] or digest != alignment.get("source_sha256")):
        raise RuntimeError("Stage-A PASS/source SHA binding required")
    header, _ = read_tsf(path)
    kind = frequency_kind(header.frequency)
    if kind != row["frequency"]:
        raise RuntimeError("declared frequency differs from frozen Registry")
    metadata, positions = _metadata_rows(path, header.attributes)
    metadata, phase = canonicalize_kdd18_timestamps(row, header, metadata)
    if row["dataset_id"] == "KDD18":
        keys = ("timestamp_canonicalization_applied", "timestamp_canonicalization_policy",
                "original_phase_counts", "canonical_phase", "num_timestamps_metadata_adjusted",
                "max_metadata_adjustment_seconds", "observation_values_modified",
                "imputation_applied", "timezone_conversion_applied")
        if phase is None or any(phase[key] != alignment.get(key) for key in keys):
            raise RuntimeError("KDD18 Stage-A timestamp policy provenance mismatch")
    channels = int(alignment["aligned_channel_count"])
    total = int(alignment["aligned_length"])
    if len(metadata) != channels or len(positions) != channels:
        raise RuntimeError("Stage-A channel count mismatch")
    geometry = SplitGeometry.make(total, int(lookback), int(horizon))
    aligned_start = datetime.fromisoformat(alignment["aligned_start"])
    aligned_end = datetime.fromisoformat(alignment["aligned_end"])
    if add_steps(aligned_start, kind, total - 1) != aligned_end:
        raise RuntimeError("Stage-A aligned endpoint mismatch")
    offsets = [step_index(item.start, aligned_start, kind) for item in metadata]
    if any(offset < 0 for offset in offsets):
        raise RuntimeError("negative aligned source offset")
    prefix = _numeric_prefix(path, positions, offsets, geometry.val_end, channels)
    train = prefix[:geometry.train_end]
    mean = train.mean(axis=0, dtype=np.float64)
    std = train.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    normalized = ((prefix.astype(np.float64) - mean) / std).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise RuntimeError("nonfinite standardized Train/Validation prefix")
    train_windows = TrainValidationWindows(normalized, geometry, "train")
    val_windows = TrainValidationWindows(normalized, geometry, "validation")
    return train_windows, val_windows, {
        "aligned_length": total, "channels": channels, "train_end": geometry.train_end,
        "val_end": geometry.val_end, "train_windows": len(train_windows),
        "validation_windows": len(val_windows), "scaler_fit_start": 0,
        "scaler_fit_end": geometry.train_end, "test_targets_decoded": False,
        "timestamp_canonicalization_policy": phase["timestamp_canonicalization_policy"] if phase else None,
    }
