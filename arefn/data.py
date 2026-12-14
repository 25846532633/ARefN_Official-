"""Portable dispatch to frozen data semantics; dataset assets are external."""
import json
from pathlib import Path

import numpy as np

from scripts.fdam_new_benchmark.stage_b.data import (
    SplitGeometry, TrainValidationWindows, load_train_validation,
)
from .integrity import ROOT, sha256


def _legacy_values(source, root, stop):
    descriptor = ROOT / source["desc_path"]
    path = root / source["data_path"]
    shape = (source["total"], source["channels"], 5)
    if (sha256(descriptor) != source["desc_sha256"] or
            tuple(json.loads(descriptor.read_text())["shape"]) != shape):
        raise ValueError("Legacy descriptor drift")
    if path.stat().st_size != int(np.prod(shape)) * 4 or sha256(path) != source["data_sha256"]:
        raise ValueError("Legacy dataset bytes or identity drift")
    values = np.fromfile(path, dtype=np.float32, count=stop * shape[1] * shape[2])
    return values.reshape(stop, *shape[1:])[:, :, 0].copy()


def legacy_scale(values, train_end):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Legacy observations")
    mean = values[:train_end].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = values[:train_end].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    normalized = (values - mean) / std
    if not np.isfinite(normalized).all():
        raise ValueError("Nonfinite Legacy standardized observations")
    return normalized


def geometry(config):
    source = config["data"]
    geometry = SplitGeometry(source["total"], source["train_end"], source["val_end"],
                             config["lookback"], config["horizon"])
    if source["family"] == "new_benchmark" and geometry != SplitGeometry.make(
            geometry.total, geometry.lookback, geometry.horizon):
        raise ValueError("Monash split geometry drift")
    return geometry


def train_validation(config, root: Path):
    source = config["data"]
    split = geometry(config)
    if source["family"] == "legacy":
        values = legacy_scale(_legacy_values(source, root, split.val_end), split.train_end)
        return (TrainValidationWindows(values, split, "train"),
                TrainValidationWindows(values, split, "validation"))
    train, validation, _ = load_train_validation(
        source["registry"], source["alignment"], split.lookback, split.horizon, project_root=root)
    return train, validation


def test_after_durable_claim(config, root: Path, claim_path: Path, identity):
    from .integrity import read_json
    claim = read_json(claim_path)
    if claim["status"] != "TEST_RUNNING" or claim["identity"] != identity:
        raise ValueError("A durable matching Test claim is required")
    # The Test decoder import and data access occur only behind that gate.
    from scripts.fdam_new_benchmark.predictor_formal.data import TestWindows, load_test_after_claim
    source = config["data"]
    split = geometry(config)
    if source["family"] == "legacy":
        values = legacy_scale(_legacy_values(source, root, split.total), split.train_end)
        return TestWindows(values, split)
    row = dict(source["registry"])
    row["formal_source_file"] = str((root / row["formal_source_file"]).resolve())
    return load_test_after_claim(row, source["alignment"], split.lookback, split.horizon,
                                 claim_status=claim["status"])
