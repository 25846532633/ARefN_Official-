"""Standalone per-cell runner using the frozen recipe and a release-local Test ledger."""
import argparse
import fcntl
import math
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.fdam_new_benchmark.stage_b.optimizer import build_optimizer_and_scheduler
from . import build_arefn
from .data import geometry, test_after_durable_claim, train_validation
from .integrity import ROOT, atomic_file, read_json, sha256, verify_sources, write_json


def epoch_metrics(model, loader, device, config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    sse = sae = elements = batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = model(x)
            expected = (len(x), config["horizon"], config["data"]["channels"])
            if prediction.shape != expected or y.shape != expected:
                raise ValueError("Prediction and target shape mismatch")
            error = prediction - y
            loss = error.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite batch loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["clip"],
                                               error_if_nonfinite=True)
                optimizer.step()
        error = error.detach()
        sse += error.square().sum().item()
        sae += error.abs().sum().item()
        elements += error.numel()
        batches += 1
    if elements != len(loader.dataset) * config["horizon"] * config["data"]["channels"]:
        raise ValueError("Incomplete window coverage")
    if not elements or not math.isfinite(sse) or not math.isfinite(sae):
        raise ValueError("Invalid aggregate metrics")
    return dict(mse=sse / elements, mae=sae / elements, elements=elements, batches=batches)


def is_better(validation, best):
    return best is None or validation["mse"] < best["mse"]


def _loader(data, config, training=False, generator=None):
    recipe = config["training"]
    return DataLoader(data, batch_size=recipe["batch_size"], num_workers=recipe["num_workers"],
                      drop_last=recipe["drop_last"], shuffle=training, generator=generator)


def _setup(seed, config, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    backend = config["training"]["backend"]
    torch.backends.cudnn.benchmark = backend["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = backend["cudnn_deterministic"]
    torch.backends.cudnn.allow_tf32 = backend["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = backend["matmul_allow_tf32"]


def _model(config, device):
    model = build_arefn(config["horizon"], config["data"]["channels"]).to(device)
    if sum(p.numel() for p in model.parameters()) != config["parameter_count"]:
        raise ValueError("Formal parameter count drift")
    return model


def _identity(config_path, binding, seed):
    return {"source_binding_sha256": binding, "configuration_sha256": sha256(config_path), "seed": seed}


@contextmanager
def _lock(folder):
    with (folder / ".run.lock").open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train_cell(config, seed, root, folder, identity, device):
    folder.mkdir(parents=True, exist_ok=False)
    with _lock(folder):
        write_json(folder / "TRAIN_STARTED.json", identity, exclusive=True)
        _setup(seed, config, device)
        train, val = train_validation(config, root)
        split = geometry(config)
        if train.starts != split.target_starts("train") or val.starts != split.target_starts("validation"):
            raise ValueError("Origin geometry drift")
        model = _model(config, device)
        optimizer, scheduler = build_optimizer_and_scheduler("FDAM", model, config["optimizer_protocol"])
        fit = _loader(train, config, training=True)
        validation = _loader(val, config)
        history = []
        best = None
        recipe = config["training"]
        for epoch in range(recipe["epochs"]):
            if recipe["rng_policy"] == "torch_manual_seed_and_loader_seed_plus_zero_based_epoch":
                torch.manual_seed(seed + epoch)
                fit = _loader(train, config, training=True,
                              generator=torch.Generator().manual_seed(seed + epoch))
            first_lr = scheduler.get_last_lr()
            train_stats = epoch_metrics(model, fit, device, config, optimizer)
            val_stats = epoch_metrics(model, validation, device, config)
            if is_better(val_stats, best):
                best = dict(val_stats, epoch=epoch + 1)
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            scheduler.step()
            history.append(dict(epoch=epoch + 1, train=train_stats, validation=val_stats, best_epoch=best["epoch"],
                                start_lr=first_lr, next_lr=scheduler.get_last_lr()))
            write_json(folder / "EPOCH_HISTORY.json", history)
            print(f"epoch={epoch + 1} validation_mse={val_stats['mse']:.12g}", flush=True)
        model.load_state_dict(best_state, strict=True)
        replay = epoch_metrics(model, validation, device, config)
        if any(abs(replay[key] - best[key]) > 1e-10 for key in ("mse", "mae")):
            raise RuntimeError("Best Validation checkpoint replay mismatch")
        checkpoint = folder / "best.pt"
        atomic_file(checkpoint, lambda handle: torch.save(dict(
            state_dict=best_state, best=best, identity=identity), handle))
        if verify_sources() != identity["source_binding_sha256"]:
            raise ValueError("Source binding changed during Train/Validation")
        write_json(folder / "VALIDATION_FROZEN.json", dict(
            identity=identity, checkpoint_sha256=sha256(checkpoint), best=best,
            validation_replay=replay, epochs=len(history), device=str(device),
            python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__),
            exclusive=True)


def frozen_checkpoints(config, dataset_dir, config_path, binding):
    frozen = {}
    for seed in config["seeds"]:
        folder = dataset_dir / f"S{seed}"
        receipt = read_json(folder / "VALIDATION_FROZEN.json")
        if (receipt["identity"] != _identity(config_path, binding, seed) or
                receipt["epochs"] != config["training"]["epochs"] or
                sha256(folder / "best.pt") != receipt["checkpoint_sha256"]):
            raise ValueError(f"Validation freeze drift: S{seed}")
        frozen[seed] = receipt
    return frozen


def test_cell(config, seed, root, folder, config_path, binding, device):
    with _lock(folder):
        frozen = frozen_checkpoints(config, folder.parent, config_path, binding)
        claim_path = folder / "TEST_CLAIM.json"
        if claim_path.exists() or (folder / "TEST_RESULT.json").exists():
            raise FileExistsError("Test already claimed in this output root")
        receipt = frozen[seed]
        _setup(seed, config, device)
        model = _model(config, device)
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["identity"] != receipt["identity"] or checkpoint["best"] != receipt["best"]:
            raise ValueError("Checkpoint metadata drift")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        write_json(claim_path, dict(status="TEST_RUNNING", identity=receipt["identity"],
                   checkpoint_sha256=receipt["checkpoint_sha256"],
                   all_seed_checkpoints={str(s): row["checkpoint_sha256"] for s, row in frozen.items()}),
                   exclusive=True)
        heldout = test_after_durable_claim(config, root, claim_path, receipt["identity"])
        split = geometry(config)
        if heldout.starts != range(split.val_end, split.total - split.horizon + 1):
            raise ValueError("Test origin geometry drift")
        stats = epoch_metrics(model, _loader(heldout, config), device, config)
        write_json(folder / "TEST_RESULT.json", dict(metrics=stats, freeze=receipt), exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inspect", "train", "test"])
    parser.add_argument("--dataset", required=True, choices=sorted(p.stem for p in (ROOT / "configs").glob("*.json")))
    parser.add_argument("--seed", type=int, choices=[42, 123, 999])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confirm-test-once", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "configs" / f"{args.dataset}.json"
    binding = verify_sources()
    config = read_json(config_path)
    if args.stage == "inspect":
        split = geometry(config)
        print(dict(dataset=args.dataset, split=split, parameter_count=config["parameter_count"],
                   train=len(split.target_starts("train")), validation=len(split.target_starts("validation")),
                   test=split.total - split.val_end - split.horizon + 1, source_binding_sha256=binding))
        return
    if args.seed is None or args.data_root is None or args.output_root is None:
        parser.error("Run stages require --seed, --data-root and --output-root.")
    root, output = args.data_root.resolve(strict=True), args.output_root.resolve()
    if not root.is_dir() or output == root or output.is_relative_to(root):
        parser.error("Use separate data and output directories.")
    if any((path / "scripts/fdam_new_benchmark/stage_b/fdam_current_v3.py").is_file()
           for path in (output, *output.parents)):
        parser.error("Store run outputs outside the source tree.")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and
            (torch.cuda.device_count() != 1 or device.index not in (None, 0))):
        parser.error("Use CPU or expose exactly one GPU via CUDA_VISIBLE_DEVICES and pass cuda:0.")
    folder = output / args.dataset / f"S{args.seed}"
    if args.stage == "train":
        train_cell(config, args.seed, root, folder, _identity(config_path, binding, args.seed), device)
    else:
        if not args.confirm_test_once:
            parser.error("Test requires explicit --confirm-test-once.")
        test_cell(config, args.seed, root, folder, config_path, binding, device)


if __name__ == "__main__":
    main()
