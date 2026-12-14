"""Narrow Monash TSF reader. Values marked '?' remain missing; no imputation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator
import math


class TSFParseError(ValueError):
    """Malformed TSF metadata or data syntax."""


class TSFUnsupportedSchemaError(TSFParseError):
    """An explicit directive says this parser cannot decode the file schema."""


@dataclass(frozen=True)
class Header:
    relation: str | None
    frequency: str | None
    horizon: int | None
    missing: bool | None
    equallength: bool | None
    attributes: tuple[tuple[str, str], ...]
    unknown_metadata: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Series:
    identifier: str
    start: datetime | None
    values: tuple[float | None, ...]
    attributes: dict[str, str]


# Only these unrecognized directives are known to be descriptive metadata.
# Other unknown keys fail closed because their effect on the schema is unknown.
HARMLESS_UNKNOWN_METADATA = frozenset({"author", "comment", "description", "license", "source", "version"})


def _decode_line(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Some Monash exports (including FRED-MD) contain Windows-1252 bytes.
        return raw.decode("cp1252")


def parse_timestamp(value: str) -> datetime | None:
    if value in ("?", "", "None"):
        return None
    for fmt in ("%Y-%m-%d %H-%M-%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise TSFParseError(f"unsupported TSF timestamp: {value!r}")


def _boolean(value: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise TSFParseError(f"invalid TSF boolean: {value!r}")
    return value.lower() == "true"


def read_tsf(path: Path) -> tuple[Header, Iterator[Series]]:
    """Parse the header and return a streaming series iterator."""
    metadata: dict[str, str] = {}
    attributes: list[tuple[str, str]] = []
    unknown: list[tuple[str, str]] = []
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = _decode_line(raw).strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "@data":
                data_line = line_number
                break
            if not line.startswith("@"):
                raise TSFParseError(f"line {line_number}: expected TSF header directive")
            fields = line[1:].split(None, 1)
            key = fields[0].lower()
            value = fields[1].strip() if len(fields) == 2 else ""
            if key == "relation":
                if "relation" in metadata or not value:
                    raise TSFParseError(f"line {line_number}: invalid or duplicate @relation")
                metadata["relation"] = value
            elif key == "attribute":
                parts = value.split()
                if len(parts) != 2 or parts[1].lower() not in ("numeric", "string", "date"):
                    raise TSFParseError(f"line {line_number}: invalid @attribute")
                if any(name == parts[0] for name, _ in attributes):
                    raise TSFParseError(f"line {line_number}: duplicate @attribute {parts[0]!r}")
                attributes.append((parts[0], parts[1].lower()))
            elif key in ("frequency", "horizon", "missing", "equallength"):
                if key in metadata:
                    raise TSFParseError(f"line {line_number}: duplicate @{key}")
                metadata[key] = value
            else:
                unknown.append((key, value))
                if key not in HARMLESS_UNKNOWN_METADATA:
                    raise TSFUnsupportedSchemaError(
                        f"line {line_number}: unknown directive @{key}; schema impact is not classified"
                    )
        else:
            raise TSFParseError("missing @data")
    if not attributes:
        raise TSFParseError("TSF has no @attribute")
    try:
        horizon = int(metadata["horizon"]) if "horizon" in metadata else None
    except ValueError as exc:
        raise TSFParseError("@horizon must be an integer") from exc
    if horizon is not None and horizon <= 0:
        raise TSFParseError("@horizon must be positive")
    header = Header(
        metadata.get("relation"), metadata.get("frequency"), horizon,
        _boolean(metadata["missing"]) if "missing" in metadata else None,
        _boolean(metadata["equallength"]) if "equallength" in metadata else None,
        tuple(attributes), tuple(unknown),
    )

    def rows() -> Iterator[Series]:
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, 1):
                if line_number <= data_line:
                    continue
                line = _decode_line(raw).strip()
                if not line or line.startswith("#"):
                    continue
                if ":" not in line:
                    raise TSFParseError(f"line {line_number}: missing values separator")
                attr_text, value_text = line.rsplit(":", 1)
                parts = attr_text.split(":", len(attributes) - 1) + [value_text]
                if len(parts) != len(attributes) + 1:
                    raise TSFParseError(f"line {line_number}: expected {len(attributes)} attributes and values")
                attrs = dict(zip((name for name, _ in attributes), parts[:-1]))
                identifier = next((attrs[name] for name, kind in attributes if kind == "string"), parts[0])
                date_field = next((attrs[name] for name, kind in attributes if kind == "date"), None)
                values: list[float | None] = []
                for token in parts[-1].split(","):
                    token = token.strip()
                    if token == "?":
                        values.append(None)
                    else:
                        try:
                            number = float(token)
                        except ValueError as exc:
                            raise TSFParseError(f"line {line_number}: invalid numeric value {token!r}") from exc
                        if not math.isfinite(number):
                            raise TSFParseError(f"line {line_number}: nonfinite value")
                        values.append(number)
                if not values:
                    raise TSFParseError(f"line {line_number}: empty series")
                yield Series(identifier, parse_timestamp(date_field) if date_field is not None else None,
                             tuple(values), attrs)

    return header, rows()
