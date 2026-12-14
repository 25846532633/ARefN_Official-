"""Separate source, snapshot, case and local output identities."""
import csv
from pathlib import Path
import shutil

from arefn.dataset_tools import require_safe_output, task
from arefn.integrity import ROOT, read_json, sha256, verify_sources, write_json

HERE = Path(__file__).resolve().parent
BINDING = ROOT / "PUBLIC_ABLATION_BINDING.json"
SEEDS = (42, 123, 999)


def verify():
    core = verify_sources()
    binding = read_json(BINDING)
    if (binding["contract"] != "AREFN_OFFICIAL_PATCHTST_ABLATIONS_V1"
            or binding["core_source_binding_sha256"] != core):
        raise ValueError("Public ablation source identity mismatch")
    for name, digest in binding["files"].items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or sha256(path) != digest:
            raise ValueError(f"Public ablation source binding drift: {name}")
    return sha256(BINDING)


def cell_config(cell):
    configuration = task(cell["dataset"])
    if cell["horizon"] != configuration["horizon"]:
        if (cell["dataset"], cell["horizon"]) != ("Exchange", 720):
            raise ValueError("Unbound historical geometry")
        configuration["horizon"] = 720
    return configuration


def read_cells():
    return read_json(HERE / "ABLATION_CELLS.json")


def select_cell(case_id):
    specification = read_cells()
    selected = next((row for row in specification["cells"] if row["id"] == case_id), None)
    if selected is None:
        raise ValueError(f"Unknown frozen cell {case_id!r}")
    return selected, specification["recipes"][selected["recipe"]]


def cases_for(mode, dataset):
    bundle = read_json(HERE / "MECHANISM_CONTRACTS.json")[mode]
    cases = [row for row in bundle["cases"] if row["dataset"] == dataset]
    if not cases:
        raise ValueError(f"No frozen {mode} cases for {dataset}")
    return bundle, cases


def fresh_output(output, *, parents=(), reserve=16*1024**2):
    path = require_safe_output(output)
    if any(path.is_relative_to(p.resolve()) for p in parents):
        raise ValueError("Output must be separate from the input roots")
    existing = next(p for p in path.parents if p.is_dir())
    if shutil.disk_usage(existing).free < reserve:
        raise OSError(f"Need at least {reserve} free bytes in the output filesystem")
    path.mkdir(parents=True, exist_ok=False)
    return path


def csv_result(path, rows):
    if not rows:
        raise ValueError("No records to write")
    header = tuple(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def seal(output, **meta):
    write_json(output / "COMPLETE.json", dict(
        meta, files_sha256={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}),
        exclusive=True)
