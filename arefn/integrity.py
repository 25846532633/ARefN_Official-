"""Public candidate source identity and filesystem receipts."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINDING = ROOT / "PUBLIC_SOURCE_BINDING.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sources():
    binding = read_json(BINDING)
    if binding["contract"] != "AREFN_OFFICIAL_PATCHTST_PUBLIC_V1":
        raise ValueError("Unknown release source binding")
    for relative, expected in binding["files"].items():
        path = ROOT / relative
        if not path.resolve().is_relative_to(ROOT) or sha256(path) != expected:
            raise ValueError(f"Release source drift: {relative}")
    return sha256(BINDING)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_file(path, emit):
    # Callers serialize writers to their own cell. Publish after fsync.
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            emit(handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        _sync_directory(path.parent)
    finally:
        if "temporary" in locals():
            temporary.unlink(missing_ok=True)


def write_json(path, value, *, exclusive=False):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if exclusive:
        # A partially written claim still blocks repeat Test after interruption.
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _sync_directory(path.parent)
    else:
        atomic_file(path, lambda handle: handle.write(payload))
