"""Inspect a frozen ablation cell or explicitly train it on Train/Validation."""
import argparse
from pathlib import Path

import torch

from arefn.data import geometry, train_validation
from arefn.integrity import atomic_file, write_json
from arefn.runner import _loader, _setup, epoch_metrics, is_better
from .contracts import cell_config, fresh_output, read_cells, select_cell, seal, verify
from .models import make, optimizer_for, state_sha


def train(cell, frozen, config, data_root, output, device, binding):
    write_json(output / "ABLATION_STARTED.json", dict(cell=cell, binding=binding, formal_test_eligible=False), exclusive=True)
    _setup(cell["seed"], config, device)
    train_data, validation = train_validation(config, data_root)
    split = geometry(config)
    if train_data.starts != split.target_starts("train") or validation.starts != split.target_starts("validation"):
        raise ValueError("Train/Validation origin drift")
    model = make(cell["strategy"], cell["horizon"], config["data"]["channels"], cell["seed"]).to(device)
    count = sum(p.numel() for p in model.parameters())
    if cell["parameter_count"] is not None and count != cell["parameter_count"]:
        raise ValueError("Freeze parameter count mismatch")
    initial = state_sha(model.state_dict())
    recipe = frozen["training"]
    optimizer, scheduler, groups = optimizer_for(model, recipe, frozen["adam"], group_frozen=frozen["group_frozen"])
    train_loader = _loader(train_data, config, training=True)
    val_loader = _loader(validation, config)
    history, best = [], None
    for epoch in range(recipe["epochs"]):
        if config["training"]["rng_policy"] == "torch_manual_seed_and_loader_seed_plus_zero_based_epoch":
            epoch_seed = cell["seed"] + epoch
            torch.manual_seed(epoch_seed)
            train_loader = _loader(train_data, config, training=True, generator=torch.Generator().manual_seed(epoch_seed))
        learning_rates = scheduler.get_last_lr()
        trained = epoch_metrics(model, train_loader, device, config, optimizer)
        validated = epoch_metrics(model, val_loader, device, config)
        if is_better(validated, best):
            best = dict(validated, epoch=epoch + 1)
            selected_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        scheduler.step()
        history.append(dict(epoch=epoch + 1, train=trained, validation=validated, best_epoch=best["epoch"],
                            start_lr=learning_rates, next_lr=scheduler.get_last_lr()))
        write_json(output / "EPOCH_HISTORY.json", history)
        print(f"{cell['id']} epoch={epoch+1} Validation MSE={validated['mse']:.12g}", flush=True)
    model.load_state_dict(selected_state, strict=True)
    replay = epoch_metrics(model, val_loader, device, config)
    if any(abs(replay[key] - best[key]) > 1e-10 for key in ("mse", "mae")) or verify() != binding:
        raise RuntimeError("Validation replay or source binding drift")
    atomic_file(output / "ablation_validation_selected.pt", lambda handle: torch.save(
        dict(state_dict=selected_state, best=best, cell=cell, experiment_binding_sha256=binding,
             formal_test_eligible=False), handle))
    write_json(output / "ABLATION_VALIDATION_SELECTED.json", dict(
        cell=cell, best=best, replay=replay, initial_state_sha256=initial, optimizer_groups=groups,
        parameter_count=count, formal_test_eligible=False))
    seal(output, status="TRAIN_VALIDATION_COMPLETE", mode="G3B_ABLATION_TRAIN_VALIDATION",
         experiment_binding_sha256=binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "inspect", "train"))
    parser.add_argument("--cell")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confirm-train-validation", action="store_true")
    args = parser.parse_args()
    binding = verify()
    if args.action == "list":
        for row in read_cells()["cells"]:
            print(row["id"], row["strategy"])
        return
    cell, recipe = select_cell(args.cell)
    config = cell_config(cell)
    if args.action == "inspect":
        print(dict(cell=cell, recipe=recipe, split=geometry(config)))
        return
    if not args.confirm_train_validation or not args.data_root or not args.output:
        parser.error("Train requires --confirm-train-validation, --data-root and fresh --output")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and
            (torch.cuda.device_count() != 1 or device.index not in (None, 0))):
        parser.error("Use CPU or expose exactly one CUDA device")
    root = args.data_root.resolve(strict=True)
    output = fresh_output(args.output, parents=(root,), reserve=128*1024**2)
    train(cell, recipe, config, root, output, device, binding)


if __name__ == "__main__":
    main()
