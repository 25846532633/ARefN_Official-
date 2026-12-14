"""Stage A CPU audits. No model, loader, training, or imputation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import tempfile
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

if __package__:
    from .tsf import TSFParseError, TSFUnsupportedSchemaError, read_tsf
else:
    from tsf import TSFParseError, TSFUnsupportedSchemaError, read_tsf


ROOT = Path(__file__).resolve().parents[3]
RECORDS = ROOT / "experiments_records/new_benchmark_stage_a_20261008"
REGISTRY = RECORDS / "DATASET_REGISTRY.json"
AUDIT_ROOT = RECORDS / "audit_outputs"
FORMAL_AUDIT_ROOT = AUDIT_ROOT / "formal_candidate"
PRELIMINARY_AUDIT_ROOT = AUDIT_ROOT / "preliminary_with_missing"
RAW_STAT_FIELDS = (
    "relation", "declared_frequency", "declared_horizon", "declared_missing", "declared_equallength",
    "num_series", "series_length_min", "series_length_median", "series_length_max",
    "start_timestamp_min", "start_timestamp_max", "missing_count", "missing_ratio",
    "leading_missing_count", "internal_missing_count", "trailing_missing_count", "duplicate_series_id",
)
RAW_FAILURE_STATUSES = {"FAIL", "FAIL_DATASET", "FAIL_PARSER", "FAIL_UNSUPPORTED_SCHEMA", "FAIL_INFRASTRUCTURE"}
RAW_CONTINUABLE = {"PASS", "WARN", "WARN_UNKNOWN_METADATA"}


class DatasetAuditError(ValueError):
    """A recognized source-data condition that makes this dataset incompatible."""


class TimestampPhaseUnsupportedError(ValueError):
    """KDD18 timestamp metadata contains a phase outside its frozen guard."""


def atomic_save(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            json.dump(data, handle, indent=2, ensure_ascii=False, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def registry() -> list[dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))["datasets"]


def source(row: dict) -> Path:
    path = ROOT / row.get("formal_source_file", row.get("source_file", ""))
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def source_variant(row: dict) -> str:
    return row.get("source_variant", row.get("formal_source_variant", "repository_formal_candidate"))


def formal_output_path(row: dict, stage: str) -> Path:
    return RECORDS / "audit_outputs/formal_candidate" / f"{row['dataset_id']}_{stage}.json"


def result_path(row: dict, stage: str) -> Path:
    formal = formal_output_path(row, stage)
    # A source switch starts a fresh audit lineage even if its files do not
    # exist yet. Never let preliminary with-missing results stand in for it.
    switched_source = row.get("formal_source_variant") == "without_missing" or "preliminary_source_file" in row
    if formal.exists() or switched_source:
        return formal
    return RECORDS / "audit_outputs" / f"{row['dataset_id']}_{stage}.json"


def sha256_if_readable(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def frequency_kind(text: str | None) -> str:
    value = (text or "").lower().replace(" ", "")
    if value in ("half_hourly", "half-hourly", "30min", "30minute", "30minutes"):
        return "30min"
    if value in ("hourly", "hour", "1hour"):
        return "1hour"
    if value in ("daily", "day", "1day"):
        return "1day"
    if value in ("monthly", "month", "1month"):
        return "1month"
    raise DatasetAuditError(f"unsupported frequency: {text!r}")


def add_steps(start: datetime, kind: str, steps: int) -> datetime:
    if kind == "1month":
        import calendar
        month_index = start.year * 12 + start.month - 1 + steps
        year, month0 = divmod(month_index, 12)
        day = min(start.day, calendar.monthrange(year, month0 + 1)[1])
        return start.replace(year=year, month=month0 + 1, day=day)
    seconds = {"30min": 1800, "1hour": 3600, "1day": 86400}[kind]
    return start + timedelta(seconds=seconds * steps)


def step_index(start: datetime, target: datetime, kind: str) -> int:
    if kind == "1month":
        steps = (target.year - start.year) * 12 + target.month - start.month
    else:
        seconds = {"30min": 1800, "1hour": 3600, "1day": 86400}[kind]
        steps = int((target - start).total_seconds() // seconds)
    if add_steps(start, kind, steps) != target:
        raise DatasetAuditError(f"timestamp off frequency grid: {start} -> {target}")
    return steps


def canonicalize_kdd18_timestamps(row: dict, header, series: list) -> tuple[list, dict | None]:
    """Canonicalize only KDD18 hourly start metadata at second phases 0 or 1."""
    if row["dataset_id"] != "KDD18":
        return series, None
    if (header.frequency or "").strip().lower() != "hourly":
        raise TimestampPhaseUnsupportedError(
            f"KDD18 timestamp canonicalization requires declared_frequency=hourly, got {header.frequency!r}"
        )
    phase_counts = {"00:00": 0, "00:01": 0}
    adjusted = 0
    canonical = []
    for item in series:
        start = item.start
        if (start is None or start.minute != 0 or start.second not in (0, 1)
                or start.microsecond != 0):
            phase = "missing" if start is None else start.strftime("%M:%S.%f")
            raise TimestampPhaseUnsupportedError(
                f"KDD18 unsupported hourly start-timestamp phase: {phase}"
            )
        phase = f"{start.minute:02d}:{start.second:02d}"
        phase_counts[phase] += 1
        if start.second == 1:
            adjusted += 1
            start = start.replace(second=0)
            canonical.append(replace(item, start=start))
        else:
            canonical.append(item)
    return canonical, {
        "timestamp_canonicalization_applied": True,
        "timestamp_canonicalization_policy": "kdd18_hourly_second_phase_0_1_to_0",
        "original_phase_counts": phase_counts,
        "canonical_phase": "00:00",
        "num_timestamps_metadata_adjusted": adjusted,
        "max_metadata_adjustment_seconds": 1 if adjusted else 0,
        "observation_values_modified": False,
        "imputation_applied": False,
        "timezone_conversion_applied": False,
    }


def raw_audit(row: dict) -> dict:
    path = source(row)
    header, series = read_tsf(path)
    lengths: list[int] = []
    starts: list[datetime] = []
    seen: set[str] = set()
    missing = leading = internal = trailing = duplicates = total = 0
    for item in series:
        if item.identifier in seen:
            duplicates += 1
        seen.add(item.identifier)
        n = len(item.values)
        lengths.append(n)
        total += n
        if item.start is not None:
            starts.append(item.start)
        missing_positions = [i for i, value in enumerate(item.values) if value is None]
        missing += len(missing_positions)
        first = next((i for i, value in enumerate(item.values) if value is not None), n)
        last = next((i for i in range(n - 1, -1, -1) if item.values[i] is not None), -1)
        leading += first
        trailing_count = n - 1 - last if last >= first else 0
        trailing += trailing_count
        internal += len(missing_positions) - first - trailing_count

    if not lengths or duplicates or (starts and len(starts) != len(lengths)):
        status = "FAIL_DATASET"
    elif missing:
        status = "BLOCKED_MISSING_PROTOCOL"
    elif header.unknown_metadata:
        status = "WARN_UNKNOWN_METADATA"
    elif ((header.missing is not None and header.missing != bool(missing)) or
          (header.equallength is not None and header.equallength != (len(set(lengths)) == 1))):
        status = "WARN"
    else:
        status = "PASS"
    return {
        "dataset_id": row["dataset_id"], "source_file": row.get("formal_source_file", row.get("source_file")),
        "source_variant": source_variant(row),
        "source_sha256": sha256_if_readable(path), "status": status,
        "error_type": None, "error_message": None,
        "relation": header.relation, "unknown_metadata": [dict(key=k, value=v) for k, v in header.unknown_metadata],
        "declared_frequency": header.frequency, "declared_horizon": header.horizon,
        "declared_missing": header.missing, "declared_equallength": header.equallength,
        "num_series": len(lengths), "series_length_min": min(lengths) if lengths else None,
        "series_length_median": statistics.median(lengths) if lengths else None,
        "series_length_max": max(lengths) if lengths else None,
        "start_timestamp_min": min(starts) if starts else None,
        "start_timestamp_max": max(starts) if starts else None,
        "missing_count": missing, "missing_ratio": missing / total if total else None,
        "leading_missing_count": leading, "internal_missing_count": internal,
        "trailing_missing_count": trailing, "duplicate_series_id": duplicates,
    }


def raw_failure(row: dict, exc: Exception) -> dict:
    if isinstance(exc, TSFUnsupportedSchemaError):
        status = "FAIL_UNSUPPORTED_SCHEMA"
    elif isinstance(exc, TSFParseError):
        status = "FAIL_PARSER"
    elif isinstance(exc, (DatasetAuditError, FileNotFoundError)):
        status = "FAIL_DATASET"
    else:
        status = "FAIL_INFRASTRUCTURE"
    failure = {
        "dataset_id": row["dataset_id"],
        "source_file": row.get("formal_source_file", row.get("source_file")),
        "source_variant": source_variant(row),
        "source_sha256": sha256_if_readable(ROOT / row.get("formal_source_file", row.get("source_file", ""))),
        "status": status, "error_type": type(exc).__name__, "error_message": str(exc),
        "relation": None, "unknown_metadata": None,
    }
    failure.update({key: None for key in RAW_STAT_FIELDS if key not in ("relation",)})
    return failure


def alignment_audit(row: dict, raw_result: dict) -> dict:
    raw_status = raw_result["status"]
    if raw_status in RAW_FAILURE_STATUSES or raw_status == "FAIL":
        return {"dataset_id": row["dataset_id"], "status": "SKIPPED_UPSTREAM_RAW_FAILURE",
                "error_type": None, "error_message": f"raw status={raw_status}"}
    raw_missing_protocol_block = raw_status == "BLOCKED_MISSING_PROTOCOL"
    if raw_status not in RAW_CONTINUABLE and not raw_missing_protocol_block:
        return {"dataset_id": row["dataset_id"], "status": "BLOCKED_UPSTREAM_RAW_STATUS",
                "error_type": None, "error_message": f"raw status={raw_status}"}

    path = source(row)
    current_sha = sha256_if_readable(path)
    if not current_sha or raw_result.get("source_sha256") != current_sha:
        raise RuntimeError(f"{row['dataset_id']}: source SHA unavailable or changed since raw audit")
    header, series_iter = read_tsf(path)
    if row["dataset_id"] == "KDD18" and (header.frequency or "").strip().lower() != "hourly":
        raise TimestampPhaseUnsupportedError(
            f"KDD18 timestamp canonicalization requires declared_frequency=hourly, got {header.frequency!r}"
        )
    kind = frequency_kind(header.frequency)
    if kind != row["frequency"]:
        raise DatasetAuditError(f"{row['dataset_id']}: declared frequency {kind} != registry {row['frequency']}")
    series, canonicalization = canonicalize_kdd18_timestamps(row, header, list(series_iter))
    starts: list[datetime] = []
    ends: list[datetime] = []
    lengths: list[int] = []
    ids: set[str] = set()
    duplicate_ids = 0
    no_start = 0
    for item in series:
        duplicate_ids += item.identifier in ids
        ids.add(item.identifier)
        lengths.append(len(item.values))
        if item.start is None:
            no_start += 1
        else:
            starts.append(item.start)
            ends.append(add_steps(item.start, kind, len(item.values) - 1))
    result = {
        "dataset_id": row["dataset_id"], "source_file": row.get("formal_source_file", row.get("source_file")),
        "source_variant": source_variant(row), "source_sha256": current_sha,
        "alignment": "common_timestamp_intersection",
        "timestamp_monotonicity": "PASS_REGULAR_GRID" if not no_start else "UNKNOWN",
        "duplicate_timestamp": 0 if not no_start else None,
        "duplicate_series_id": duplicate_ids, "source_channel_count": len(lengths),
        "missing_start_timestamp_count": no_start,
    }
    if canonicalization is not None:
        result.update(canonicalization)
    if not lengths or duplicate_ids or (no_start and no_start != len(lengths)):
        result.update(status="FAIL_DATASET", reason="empty, duplicate identifier, or mixed timestamp availability", aligned_length=None)
        return result
    if no_start:
        result.update(status="WARN", reason="No timestamps; positional alignment policy must be frozen", aligned_length=None)
        return result
    common_start, common_end = max(starts), min(ends)
    if common_end < common_start:
        result.update(status="FAIL_DATASET", reason="empty timestamp intersection", aligned_length=0)
        return result
    offsets = [step_index(start, common_start, kind) for start in starts]
    aligned_length = step_index(common_start, common_end, kind) + 1
    for start, offset, length in zip(starts, offsets, lengths):
        if offset < 0 or offset + aligned_length > length:
            raise DatasetAuditError("intersection outside a channel")
        if add_steps(start, kind, offset + aligned_length - 1) != common_end:
            raise DatasetAuditError("channel timestamp grid mismatch")
    aligned_missing = 0
    for item, offset in zip(series, offsets):
        aligned_missing += sum(value is None for value in item.values[offset:offset + aligned_length])
    loss = sum(lengths) - aligned_length * len(lengths)
    result.update(aligned_start=common_start, aligned_end=common_end,
                  aligned_length=aligned_length, aligned_channel_count=len(lengths),
                  source_length_sum=sum(lengths), intersection_lost_elements=loss,
                  intersection_loss_ratio=loss / sum(lengths), aligned_missing_count=aligned_missing,
                  raw_missing_protocol_block=raw_missing_protocol_block,
                  status=("BLOCKED_MISSING_PROTOCOL" if aligned_missing else
                          "WARN_MISSING_OUTSIDE_ALIGNMENT" if raw_missing_protocol_block else
                          "WARN_UNKNOWN_METADATA" if header.unknown_metadata or raw_status == "WARN_UNKNOWN_METADATA" else "PASS"))
    return result


def window_row(dataset_id: str, horizon: int, n: int, lookback: int = 336) -> dict:
    train_end = n * 70 // 100
    val_end = n * 80 // 100
    train = max(0, train_end - lookback - horizon + 1)
    val_first = max(train_end, lookback)
    val = max(0, val_end - horizon - val_first + 1)
    test_first = max(val_end, lookback)
    test = max(0, n - horizon - test_first + 1)
    return dict(dataset_id=dataset_id, horizon=horizon, lookback=lookback, N=n,
                train_end=train_end, val_end=val_end, test_start=val_end,
                num_train_windows=train, num_val_windows=val, num_test_windows=test)


def write_csv_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def window_identity(row: dict) -> tuple[str, str, str]:
    return str(row["dataset_id"]), str(row["lookback"]), str(row["horizon"])


def expected_window_identities(rows: list[dict]) -> set[tuple[str, str, str]]:
    return {
        (str(row["dataset_id"]), str(lookback), str(horizon))
        for row in rows for lookback in row.get("candidate_lookbacks", [336])
        for horizon in row["candidate_horizons"]
    }


def merge_window_rows(existing_rows: list[dict], updates: list[dict],
                      expected: set[tuple[str, str, str]]) -> list[dict]:
    merged: dict[tuple[str, str, str], dict] = {}
    order: list[tuple[str, str, str]] = []
    for row in existing_rows:
        key = window_identity(row)
        if key in merged:
            raise ValueError(f"duplicate existing window identity: {key}")
        merged[key] = row
        order.append(key)
    seen_updates: set[tuple[str, str, str]] = set()
    for row in updates:
        key = window_identity(row)
        if key in seen_updates or key not in expected:
            raise ValueError(f"duplicate or unexpected updated window identity: {key}")
        seen_updates.add(key)
        if key not in merged:
            order.append(key)
        merged[key] = row
    if set(merged) != expected or len(merged) != len(expected):
        raise ValueError(f"compatibility matrix must retain exactly {len(expected)} expected identities; found {len(merged)}")
    return [merged[key] for key in order]


def raw_stage(rows: list[dict]) -> int:
    failed = False
    for row in rows:
        path = formal_output_path(row, "raw")
        try:
            result = raw_audit(row)
        except Exception as exc:  # dataset-isolated: preserve results for remaining sources
            result = raw_failure(row, exc)
        atomic_save(path, result)
        print(f"{row['dataset_id']} {result['status']} {path.relative_to(ROOT)}", flush=True)
        failed |= result["status"] in RAW_FAILURE_STATUSES or result["status"] == "FAIL"
    return 1 if failed else 0


def alignment_stage(rows: list[dict]) -> int:
    failed = False
    for row in rows:
        out = formal_output_path(row, "alignment")
        raw_path = formal_output_path(row, "raw")
        if not raw_path.is_file():
            result = {"dataset_id": row["dataset_id"], "status": "SKIPPED_UPSTREAM_RAW_FAILURE",
                      "error_message": "raw result missing"}
        else:
            try:
                raw = json.loads(raw_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raw = None
                result = {"dataset_id": row["dataset_id"], "status": "SKIPPED_UPSTREAM_RAW_FAILURE",
                          "error_message": f"raw result unreadable: {exc}"}
            if not isinstance(raw, dict) or not isinstance(raw.get("status"), str):
                raw = None
                result = {"dataset_id": row["dataset_id"], "status": "SKIPPED_UPSTREAM_RAW_FAILURE",
                          "error_message": "raw result has invalid schema"}
            if raw is None:
                pass
            elif raw.get("status") in RAW_FAILURE_STATUSES or raw.get("status") == "FAIL":
                result = {"dataset_id": row["dataset_id"], "status": "SKIPPED_UPSTREAM_RAW_FAILURE",
                          "error_message": f"raw status={raw.get('status')}"}
            elif raw.get("status") not in RAW_CONTINUABLE and raw.get("status") != "BLOCKED_MISSING_PROTOCOL":
                result = {"dataset_id": row["dataset_id"], "status": "BLOCKED_UPSTREAM_RAW_STATUS",
                          "error_message": f"raw status={raw.get('status')}"}
            else:
                try:
                    result = alignment_audit(row, raw)
                except Exception as exc:
                    if isinstance(exc, TimestampPhaseUnsupportedError):
                        status = "FAIL_TIMESTAMP_PHASE_UNSUPPORTED"
                    elif isinstance(exc, TSFUnsupportedSchemaError):
                        status = "FAIL_UNSUPPORTED_SCHEMA"
                    elif isinstance(exc, TSFParseError):
                        status = "FAIL_PARSER"
                    elif isinstance(exc, (DatasetAuditError, FileNotFoundError)):
                        status = "FAIL_DATASET"
                    else:
                        status = "FAIL_INFRASTRUCTURE"
                    result = {"dataset_id": row["dataset_id"], "status": status,
                              "error_type": type(exc).__name__, "error_message": str(exc)}
        atomic_save(out, result)
        print(f"{row['dataset_id']} {result['status']} {out.relative_to(ROOT)}", flush=True)
        failed |= result["status"].startswith("FAIL_") or result["status"] == "FAIL"
    return 1 if failed else 0


def windows_stage(rows: list[dict]) -> int:
    output_rows: list[dict] = []
    failed = False
    for row in rows:
        path = result_path(row, "alignment")
        if not path.is_file():
            alignment = {"status": "NOT_RUN"}
        else:
            try:
                alignment = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                alignment = {"status": "FAIL_PARSER"}
            if not isinstance(alignment, dict) or not isinstance(alignment.get("status"), str):
                alignment = {"status": "FAIL_PARSER"}
        status = alignment.get("status", "FAIL_DATASET")
        for lookback in row.get("candidate_lookbacks", [336]):
            for horizon in row["candidate_horizons"]:
                if status in ("PASS", "WARN_UNKNOWN_METADATA", "WARN_MISSING_OUTSIDE_ALIGNMENT"):
                    entry = window_row(row["dataset_id"], horizon, alignment["aligned_length"], lookback=lookback)
                    entry["status"] = ("PASS" if min(entry["num_train_windows"], entry["num_val_windows"],
                                                       entry["num_test_windows"]) > 0 else "FAIL_DATASET")
                    if entry["status"] == "PASS" and status != "PASS":
                        entry["status"] = status
                else:
                    if status in RAW_FAILURE_STATUSES or status.startswith("FAIL_") or status.startswith("SKIPPED_") or status == "FAIL":
                        window_status = "SKIPPED_UPSTREAM_ALIGNMENT_FAILURE"
                    elif status == "NOT_RUN":
                        window_status = "SKIPPED_UPSTREAM_ALIGNMENT_FAILURE"
                    else:
                        window_status = "BLOCKED_UPSTREAM_ALIGNMENT_STATUS"
                    entry = {"dataset_id": row["dataset_id"], "horizon": horizon, "lookback": lookback,
                             "N": None, "train_end": None, "val_end": None, "test_start": None,
                             "num_train_windows": None, "num_val_windows": None, "num_test_windows": None,
                             "status": window_status}
                entry["source_variant"] = source_variant(row)
                entry["formal_source_file"] = row.get("formal_source_file", row.get("source_file"))
                output_rows.append(entry)
                failed |= entry["status"].startswith("FAIL_")
    matrix_path = RECORDS / "DATASET_HORIZON_COMPATIBILITY.csv"
    if matrix_path.exists():
        with matrix_path.open(newline="", encoding="utf-8") as handle:
            existing_rows = list(csv.DictReader(handle))
    else:
        existing_rows = []
    full_expected = expected_window_identities(registry())
    merged_rows = merge_window_rows(existing_rows, output_rows, full_expected)
    if len(merged_rows) != len(full_expected) or len({window_identity(row) for row in merged_rows}) != len(full_expected):
        raise AssertionError(f"final dataset/lookback/horizon matrix must contain {len(full_expected)} unique rows")
    write_csv_atomic(matrix_path, merged_rows)
    print(f"{len(merged_rows)} dataset/lookback/horizon rows retained; {len(output_rows)} updated", flush=True)
    return 1 if failed else 0


def summary_stage(rows: list[dict]) -> int:
    summary: dict = {}
    core_pass = True
    normalized: dict[str, dict[str, str]] = {}
    for row in rows:
        dataset_id = row["dataset_id"]
        summary[dataset_id] = {}
        normalized[dataset_id] = {}
        for stage in ("raw", "alignment"):
            path = result_path(row, stage)
            if not path.exists():
                status = "NOT_RUN"
            else:
                try:
                    artifact = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(artifact, dict):
                        raise ValueError("audit result root must be a JSON object")
                    status = artifact.get("status", "FAIL_PARSER")
                    if status == "FAIL":
                        reason = str(artifact.get("error_message") or artifact.get("reason") or "")
                        if stage == "alignment" and normalized[dataset_id].get("raw") in RAW_FAILURE_STATUSES:
                            status = "SKIPPED_UPSTREAM_RAW_FAILURE"
                        elif stage == "raw" and ("@relation" in reason or "unsupported @" in reason or "TSF" in reason):
                            status = "FAIL_PARSER"
                        else:
                            status = "FAIL_DATASET"
                except (OSError, json.JSONDecodeError, ValueError):
                    status = "FAIL_PARSER"
            summary[dataset_id][stage] = status
            normalized[dataset_id][stage] = status
            core_pass &= status == "PASS"
        core_pass &= summary[dataset_id]["raw"] == "PASS" and summary[dataset_id]["alignment"] == "PASS"
        summary[dataset_id]["formal_source_variant"] = source_variant(row)
        summary[dataset_id]["formal_source_file"] = row.get("formal_source_file", row.get("source_file"))
        if "preliminary_source_file" in row:
            preliminary = {}
            for stage in ("raw", "alignment"):
                path = RECORDS / "audit_outputs/preliminary_with_missing" / f"{dataset_id}_{stage}.json"
                preliminary[stage] = json.loads(path.read_text(encoding="utf-8")).get("status", "FAIL_PARSER") if path.exists() else "NOT_RUN"
            summary[dataset_id]["preliminary_source_variant"] = row.get("preliminary_source_variant")
            summary[dataset_id]["preliminary_source_file"] = row["preliminary_source_file"]
            summary[dataset_id]["preliminary"] = preliminary
    window_path = RECORDS / "DATASET_HORIZON_COMPATIBILITY.csv"
    expected_configurations = None
    if window_path.exists():
        with window_path.open(newline="", encoding="utf-8") as handle:
            window_rows = list(csv.DictReader(handle))
        summary["dataset_horizon_rows"] = len(window_rows)
        summary["dataset_horizon_statuses"] = {
            row["dataset_id"] + ":L" + row["lookback"] + ":H" + row["horizon"]: row["status"]
            for row in window_rows
        }
        expected_configurations = sum(len(d.get("candidate_lookbacks", [336])) * len(d["candidate_horizons"]) for d in rows)
        core_pass &= len(window_rows) == expected_configurations and all(row["status"] == "PASS" for row in window_rows)
    else:
        summary["dataset_horizon_rows"] = "NOT_RUN"
        core_pass = False
    with (RECORDS / "MONASH_DEVELOPMENT_MATRIX.csv").open(newline="", encoding="utf-8") as handle:
        matrix = list(csv.DictReader(handle))
    if len(matrix) not in (24, 28):
        raise AssertionError("Stage-A candidate matrix must have 24 historical or 28 V3 rows")
    if expected_configurations is not None:
        core_pass &= len(matrix) == 2 * expected_configurations
    if len(matrix) == 28:
        identity_fields = ("dataset_id", "source_variant", "lookback", "horizon", "method", "seed")
        identities_complete = all(all(field in cell for field in identity_fields) for cell in matrix)
        core_pass &= identities_complete
        if identities_complete:
            identities = {tuple(cell[field] for field in identity_fields) for cell in matrix}
            core_pass &= len(identities) == 28
            if window_path.exists():
                core_pass &= {(cell["dataset_id"], cell["lookback"], cell["horizon"])
                              for cell in matrix} == {window_identity(row) for row in window_rows}
            else:
                core_pass = False
            core_pass &= {cell["method"] for cell in matrix} == {"PatchTST", "FDAM"}
            core_pass &= {cell["seed"] for cell in matrix} == {"42"}
            core_pass &= {cell.get("execution_status") for cell in matrix} == {"NOT_AUTHORIZED"}
    summary["development_matrix_rows"] = len(matrix)
    # This Stage-A task prepares a candidate matrix only; training requires a later decision.
    summary["required_data_gates_passed"] = bool(core_pass)
    summary["stage_b_authorized"] = False
    if len(matrix) == 28:
        summary["protocol_amendment"] = "FREDMD_LOOKBACK_EXPANSION_V3"
        summary["historical_summary"] = "audit_outputs/STAGE_A_SUMMARY.json"
        target = RECORDS / "audit_outputs/STAGE_A_V3_GEOMETRY_AMENDMENT.json"
    else:
        target = RECORDS / "audit_outputs/STAGE_A_SUMMARY.json"
    atomic_save(target, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("raw", "alignment", "windows", "summary"))
    parser.add_argument("--dataset-ids", nargs="+", help="limit this stage to named registry dataset IDs")
    args = parser.parse_args()
    rows = registry()
    if args.dataset_ids:
        by_id = {row["dataset_id"]: row for row in rows}
        unknown = set(args.dataset_ids) - set(by_id)
        if unknown:
            parser.error(f"unknown dataset IDs: {', '.join(sorted(unknown))}")
        rows = [by_id[dataset_id] for dataset_id in args.dataset_ids]
    if args.stage == "raw":
        return raw_stage(rows)
    if args.stage == "alignment":
        return alignment_stage(rows)
    if args.stage == "windows":
        return windows_stage(rows)
    return summary_stage(rows)


if __name__ == "__main__":
    raise SystemExit(main())
