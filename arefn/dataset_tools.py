"""Convert and audit explicit external dataset artifacts. This module constructs no model."""
import argparse
import csv
from datetime import datetime
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from scripts.fdam_new_benchmark.stage_a.audit import canonicalize_kdd18_timestamps, frequency_kind, step_index
from scripts.fdam_new_benchmark.stage_a.tsf import read_tsf
from scripts.fdam_new_benchmark.stage_b.data import _metadata_rows, _numeric_prefix
from .data import geometry
from .integrity import ROOT, read_json, sha256, verify_sources

CALENDAR_STEPS = {"ETTh1": 24, "ETTm1": 96, "Exchange": 1, "Weather": 144}
SPLITS = ("train", "val", "test")
ARCHIVES = {
    "AED": ("australian_electricity_demand_dataset.zip", "c9ec3ee8e81cd78d9edd2a29a7a2640b"),
    "KDD18": ("kdd_cup_2018_dataset_without_missing_values.zip", "b6fdac5404f3a3a338932aa78637214d"),
    "Oikolab": ("oikolab_weather_dataset.zip", "40675cede7f925e3f0734ccd813f761b"),
}


def task(dataset):
    return read_json(ROOT / "configs" / f"{dataset}.json")


def artifact(config, root):
    source = config["data"]
    if source["family"] == "legacy":
        return root / source["data_path"], source["data_sha256"]
    row = source["registry"]
    return root / row["formal_source_file"], row["formal_source_sha256"]


def require_safe_output(path):
    path = path.resolve()
    for ancestor in (path, *path.parents):
        if (ancestor / "experiments_records/fdam_scale_only_exploratory_v1/PROTOCOL_21.json").is_file():
            raise ValueError("The original research checkout is read-only")
    return path


def _arrays_from_splits(config, directory):
    source = config["data"]
    values, times = [], []
    for key in SPLITS:
        x = np.load(directory / f"{key}_data.npy", allow_pickle=False, mmap_mode="r")
        t = np.load(directory / f"{key}_timestamps.npy", allow_pickle=False, mmap_mode="r")
        if (x.ndim != 2 or x.shape[1] != source["channels"] or not len(x)
                or t.shape != (len(x), 4) or x.dtype != np.float32 or t.dtype != np.float32):
            raise ValueError(f"Unexpected {key} NPY shape or dtype")
        values.append(x)
        times.append(t)
    lengths = [len(x) for x in values]
    if sum(lengths) != source["total"]:
        raise ValueError("The concatenated NPY row count disagrees with the frozen task")
    return np.concatenate(values), np.concatenate(times), {"source_partition_rows": lengths}


def parse_date(text):
    try:
        result = datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d"):
            try:
                result = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"Unsupported CSV timestamp: {text!r}")
    if result.tzinfo is not None:
        raise ValueError("Use the source's original naive timestamps")
    return result


def _arrays_from_csv(config, path, encoding):
    source = config["data"]
    n, channels = source["total"], source["channels"]
    dataset = config["dataset"]
    dates = []
    values = np.empty((n, channels), dtype="<f4")
    with path.open(encoding=encoding, newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows)
        if (len(header) != channels + 1 or header[0].strip().lower() != "date"
                or len(set(header[1:])) != channels):
            raise ValueError("Expected one date column followed by the original ordered variables")
        for index, row in enumerate(rows):
            if index == n:
                if dataset not in ("ETTh1", "ETTm1"):
                    raise ValueError("Source CSV has too many rows")
                break  # BasicTS ETT keeps the first 20 × 30 days of rows.
            if len(row) != channels + 1:
                raise ValueError(f"Invalid CSV width at index {index}")
            stamp = parse_date(row[0].strip())
            # BasicTS preserves row order, including any calendar irregularities.
            dates.append(stamp)
            values[index] = [float(token) for token in row[1:]]
    if len(dates) != n:
        raise ValueError("Too few observations for the frozen task")
    steps = CALENDAR_STEPS[dataset]
    calendar = np.asarray([(index % steps / steps, d.weekday() / 7, (d.day - 1) / 31,
                            (d.timetuple().tm_yday - 1) / 366) for index, d in enumerate(dates)], dtype="<f4")
    nonincreasing = sum(current <= previous for previous, current in zip(dates, dates[1:]))
    return values, calendar, {"variables": header[1:], "first_time": dates[0].isoformat(),
                              "last_time": dates[-1].isoformat(), "nonincreasing_date_steps": nonincreasing}


def reconstruct(config, *, split_dir=None, source_csv=None, encoding="utf-8-sig"):
    if (split_dir is None) == (source_csv is None):
        raise ValueError("Specify one conversion input")
    values, calendar, details = (_arrays_from_splits(config, split_dir) if split_dir is not None
                                 else _arrays_from_csv(config, source_csv, encoding))
    if not np.isfinite(values).all() or not np.isfinite(calendar).all():
        raise ValueError("Nonfinite observations or calendar features")
    out = np.empty((*values.shape, 5), dtype="<f4", order="C")
    out[:, :, 0] = values
    out[:, :, 1:] = calendar[:, None, :]
    return out, details


def install_legacy(config, out, root):
    target, expected = artifact(config, root)
    source = config["data"]
    descriptor = ROOT / source["desc_path"]
    result = hashlib.sha256(memoryview(out).cast("B")).hexdigest()
    if result != expected:
        raise ValueError(f"Five-plane SHA256 mismatch. Expected {expected}, obtained {result}. No output installed.")
    if sha256(descriptor) != source["desc_sha256"]:
        raise ValueError("Frozen descriptor drift")
    target = require_safe_output(target)
    desc_out = target.with_name("desc.json")
    if target.exists() or desc_out.exists() or desc_out.is_symlink():
        raise FileExistsError("Use a fresh external output directory for conversion")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(memoryview(out).cast("B"))
    with desc_out.open("xb") as handle:
        handle.write(descriptor.read_bytes())
    if sha256(target) != expected or sha256(desc_out) != source["desc_sha256"]:
        raise ValueError("Post-write identity verification failed")
    return {"data_sha256": result, "descriptor_sha256": source["desc_sha256"], "status": "BYTE_IDENTICAL"}


def place_tsf(config, archive, root):
    name, expected_md5 = ARCHIVES[config["dataset"]]
    with archive.open("rb") as handle:
        digest = hashlib.md5()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if archive.name != name or digest.hexdigest() != expected_md5:
        raise ValueError("Archive does not match the pinned Zenodo publication filename and MD5")
    target, expected = artifact(config, root)
    target = require_safe_output(target)
    with ZipFile(archive) as source:
        members = [i for i in source.infolist() if not i.is_dir() and Path(i.filename).name == target.name]
        if len(members) != 1 or members[0].file_size > 20_000_000:
            raise ValueError("Expected one bounded archive TSF member")
        data = source.read(members[0])
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unpacked TSF does not match frozen SHA256")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(data)
    return {"archive_md5": expected_md5, "tsf_sha256": expected, "status": "BYTE_IDENTICAL"}


def read_series_for_audit(config, root, stop):
    """Numerical data only, without TestWindows or a model. Verify source first."""
    source = config["data"]
    path, expected = artifact(config, root)
    if sha256(path) != expected:
        raise ValueError(f"Frozen dataset SHA256 mismatch: {path.name}")
    if source["family"] == "legacy":
        shape = (source["total"], source["channels"], 5)
        mapped = np.memmap(path, dtype="<f4", mode="r", shape=shape)
        return np.array(mapped[:stop, :, 0], copy=True), {}
    row, info = source["registry"], source["alignment"]
    header, _ = read_tsf(path)
    metadata, positions = _metadata_rows(path, header.attributes)
    metadata, phase = canonicalize_kdd18_timestamps(row, header, metadata)
    kind = frequency_kind(header.frequency)
    ordered_ids = [m.identifier for m in metadata]
    if len(set(ordered_ids)) != source["channels"] or len(positions) != source["channels"]:
        raise ValueError("TSF series order or channel count drift")
    if phase and any(info[k] != v for k, v in phase.items()):
        raise ValueError("KDD18 timestamp policy drift")
    start = datetime.fromisoformat(info["aligned_start"])
    offsets = [step_index(m.start, start, kind) for m in metadata]
    if min(offsets) < 0 or kind != row["frequency"]:
        raise ValueError("TSF alignment drift")
    values = _numeric_prefix(path, positions, offsets, stop, source["channels"])
    return values, dict(aligned_start=info["aligned_start"], aligned_end=info["aligned_end"],
                        phase=phase, first_series=ordered_ids[0], last_series=ordered_ids[-1],
                        series_order_sha256=hashlib.sha256("\n".join(ordered_ids).encode()).hexdigest(),
                        raw_frequency=header.frequency, missing_declared=header.missing,
                        min_offset=min(offsets), max_offset=max(offsets))


def fit_scaler(raw, config):
    train = raw[:config["data"]["train_end"]]
    mu, sigma = train.mean(0, dtype=np.float64), train.std(0, dtype=np.float64)
    if config["data"]["family"] == "legacy":
        mu, sigma = mu.astype(np.float32), sigma.astype(np.float32)
    zeros = int((sigma == 0).sum())
    sigma[sigma == 0] = 1
    return mu, sigma, zeros


def apply_scaler(raw, mu, sigma, config):
    values = raw if config["data"]["family"] == "legacy" else raw.astype(np.float64)
    return ((values - mu) / sigma).astype("<f4", copy=False)


def target_hash(values, first, stop, horizon):
    """Hash [origin,H,C] targets in ascending origin, with no Test loader."""
    digest = hashlib.sha256()
    for origin in range(first, stop):
        digest.update(memoryview(np.ascontiguousarray(values[origin:origin+horizon], dtype="<f4")).cast("B"))
    return digest.hexdigest()


def fingerprints(config, root, archived_heldout=False):
    g = geometry(config)
    raw, alignment = read_series_for_audit(config, root, g.total if archived_heldout else g.val_end)
    mean, std, constants = fit_scaler(raw, config)
    values = apply_scaler(raw, mean, std, config)
    result = dict(dataset=config["dataset"], data_sha256=artifact(config, root)[1],
                  scaler_moments_sha256=hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest(),
                  constant_train_channels=constants, alignment=alignment)
    for name, starts in (("train", g.target_starts("train")), ("validation", g.target_starts("validation"))):
        result[f"{name}_target_sha256"] = target_hash(values, starts.start, starts.stop, g.horizon)
    if archived_heldout:
        archived = read_json(ROOT / "verification/ARCHIVED_TARGET_FINGERPRINTS.json")["datasets"][config["dataset"]]
        stop = g.total-g.horizon+1
        digest = target_hash(values, g.val_end, stop, g.horizon)
        if (g.horizon != archived["horizon"] or stop - g.val_end != archived["origins"]
                or digest != archived["target_sha256"]):
            raise ValueError("Archived held-out target fingerprint mismatch")
        result["archived_test_target_sha256"] = digest
        result["heldout_scope"] = "TARGET_FINGERPRINT_ONLY_NO_LOADER_OR_MODEL"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("convert-legacy", "place-tsf", "verify", "fingerprint"))
    parser.add_argument("--dataset", required=True, choices=sorted(p.stem for p in (ROOT/"configs").glob("*.json")))
    parser.add_argument("--data-root", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--split-dir", type=Path)
    inputs.add_argument("--source-csv", type=Path)
    inputs.add_argument("--archive", type=Path)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--verify-archived-test-target-hash", action="store_true",
                        help="Data-only comparison after Validation freeze. No Test loader or model.")
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("The frozen Legacy runtime requires a little-endian host.")
    verify_sources()
    config = task(args.dataset)
    if args.command == "convert-legacy":
        if args.dataset not in CALENDAR_STEPS or not (args.split_dir or args.source_csv):
            parser.error("Legacy conversion requires --split-dir or --source-csv for a Legacy task.")
        out, details = reconstruct(config, split_dir=args.split_dir, source_csv=args.source_csv, encoding=args.encoding)
        print(install_legacy(config, out, args.data_root), details)
    elif args.command == "fingerprint":
        print(fingerprints(config, args.data_root, args.verify_archived_test_target_hash))
    elif args.command == "place-tsf":
        if args.dataset not in ARCHIVES or not args.archive:
            parser.error("Monash placement requires its official --archive.")
        print(place_tsf(config, args.archive, args.data_root))
    else:
        from .data import train_validation
        train, val = train_validation(config, args.data_root)
        print(dict(status="BOUND_TRAIN_VALIDATION", train_windows=len(train), validation_windows=len(val),
                   sha256=artifact(config, args.data_root)[1]))


if __name__ == "__main__":
    main()
