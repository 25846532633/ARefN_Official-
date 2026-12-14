"""One CPU Train update and two Validation batches on real frozen data."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.fdam_new_benchmark.stage_b.optimizer import build_optimizer_and_scheduler
from .data import geometry, train_validation
from .dataset_tools import apply_scaler, fit_scaler, read_series_for_audit, require_safe_output, task
from .integrity import ROOT, verify_sources, write_json
from .runner import _model, _setup, epoch_metrics


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _origin_batches(dataset, batches):
    return [[dataset.starts[i] for i in row] for row in batches]


def smoke(config, data_root, folder, binding):
    # This guard is installed before either split can be opened.
    class BlockHeldoutDecoder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith("scripts.fdam_new_benchmark.predictor_formal"):
                raise RuntimeError("Held-out loader is forbidden during SMOKE_TEST")
    if any(n.startswith("scripts.fdam_new_benchmark.predictor_formal") for n in sys.modules):
        raise RuntimeError("Use a fresh SMOKE_TEST process")
    sys.meta_path.insert(0, BlockHeldoutDecoder())
    started = time.monotonic()
    dataset = config["dataset"]
    device = torch.device("cpu")
    seed = 42
    _setup(seed, config, device)
    train, val = train_validation(config, data_root)
    g = geometry(config)
    if train.starts != g.target_starts("train") or val.starts != g.target_starts("validation"):
        raise ValueError("Train/Validation origin geometry disagrees with the bound task")
    raw, data_audit = read_series_for_audit(config, data_root, g.val_end)
    mean, std, constants = fit_scaler(raw, config)
    scaled = apply_scaler(raw, mean, std, config)
    if not np.array_equal(val.values, scaled) or not np.array_equal(train.values, scaled):
        raise ValueError("Independent Train-only normalizer disagrees with the loader")
    for part in (train, val):
        for index in (0, len(part) - 1):
            origin = part.starts[index]
            x, y = part[index]
            if not (np.array_equal(x.numpy(), scaled[origin-g.lookback:origin])
                    and np.array_equal(y.numpy(), scaled[origin:origin+g.horizon])):
                raise ValueError("Boundary window disagrees with the audited array")
    print("BOUND_DATA_AND_SCALER_PASS", flush=True)

    model = _model(config, device)
    optimizer, _ = build_optimizer_and_scheduler("FDAM", model, config["optimizer_protocol"])
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if parameter.requires_grad}
    train_batches = [[0]] if dataset == "KDD18" else [[0, len(train) - 1]]
    val_batches = [[0, len(val)//2], [len(val)-1]]
    fit = Subset(train, train_batches[0])
    validation = Subset(val, [i for batch in val_batches for i in batch])
    train_stats = epoch_metrics(model, DataLoader(fit, batch_size=len(fit)), device, config, optimizer)
    changed = {name for name, parameter in model.named_parameters() if parameter.requires_grad
               and not torch.equal(before[name], parameter)}
    groups = ["patchtst.", "residual_branch.", "gate."]
    if not all(any(name.startswith(group) for name in changed) for group in groups):
        raise RuntimeError("An expected optimizer group did not update")
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Invalid gradient during SMOKE_TEST")

    predictions = []
    with torch.inference_mode():
        hook = model.register_forward_hook(lambda m, inp, pred: predictions.append(pred.detach().numpy().copy()))
        try:
            val_stats = epoch_metrics(model, DataLoader(validation, batch_size=2), device, config)
        finally:
            hook.remove()
    targets = np.stack([val[i][1].numpy() for row in val_batches for i in row])
    errors = np.concatenate(predictions).astype(np.float64) - targets.astype(np.float64)
    independent = dict(mse=float((errors ** 2).mean()), mae=float(np.abs(errors).mean()),
                       elements=errors.size)
    for metric in ("mse", "mae"):
        if not np.isclose(independent[metric], val_stats[metric], rtol=2e-6, atol=1e-9):
            raise ValueError(f"Independent metric disagrees: {metric}")
    if independent["elements"] != val_stats["elements"]:
        raise ValueError("Validation element count drift")
    return dict(status="PASS", run_kind="SMOKE_TEST", eligible_for_formal_test=False,
                dataset=dataset, seed=seed, device=str(device), source_binding_sha256=binding,
                train_windows=len(train), validation_windows=len(val), train_origin_bounds=[train.starts[0], train.starts[-1]],
                validation_origin_bounds=[val.starts[0], val.starts[-1]], scaler_fit=[0, g.train_end],
                scaler_precision=str(mean.dtype), scaler_sha256=[_digest(mean), _digest(std)],
                constant_train_channels=constants, aligned_data=data_audit,
                train_batch_origins=_origin_batches(train, train_batches),
                validation_batch_origins=_origin_batches(val, val_batches),
                train_input_shapes=[[len(b), g.lookback, config["data"]["channels"]] for b in train_batches],
                train_output_shapes=[[len(b), g.horizon, config["data"]["channels"]] for b in train_batches],
                validation_batch_sizes=[len(b) for b in val_batches], train=train_stats,
                validation=val_stats, independent_validation=independent,
                validation_max_abs_difference=max(abs(independent[k] - val_stats[k]) for k in ("mse", "mae")),
                changed_tensors=len(changed), optimizer_steps=1, elapsed_seconds=time.monotonic() - started,
                heldout_decoder_imported=False, formal_test_forwards=0, formal_receipts=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(p.stem for p in (ROOT/"configs").glob("*.json")))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    binding = verify_sources()
    root, output = args.data_root.resolve(strict=True), require_safe_output(args.output_root)
    if not root.is_dir() or output.is_relative_to(root):
        parser.error("Use separate data and SMOKE_TEST output roots.")
    folder = output / "SMOKE_TEST" / args.dataset
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "SMOKE_STARTED.json", dict(run_kind="SMOKE_TEST", dataset=args.dataset,
                  eligible_for_formal_test=False), exclusive=True)
    try:
        result = smoke(task(args.dataset), root, folder, binding)
    except BaseException as exc:
        write_json(folder / "SMOKE_FAILED.json", dict(run_kind="SMOKE_TEST", error=repr(exc),
                      eligible_for_formal_test=False), exclusive=True)
        raise
    write_json(folder / "SMOKE_RESULT.json", result, exclusive=True)
    print(args.dataset, "SMOKE_TEST_PASS", flush=True)


if __name__ == "__main__":
    main()
