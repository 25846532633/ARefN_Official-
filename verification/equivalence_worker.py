"""Synthetic-only comparison worker. Model and protocol imports resolve in one tree."""
import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import sys


def tensor_digest(tensor):
    cpu = tensor.detach().cpu().contiguous()
    return {
        "shape": list(cpu.shape), "dtype": str(cpu.dtype),
        "sha256": hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
    }


def summarize(value):
    import torch

    if torch.is_tensor(value):
        return tensor_digest(value)
    if isinstance(value, Mapping):
        return {str(k): summarize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [summarize(v) for v in value]
    return value


def shape_schema(model):
    return [
        (name, tuple(param.shape), str(param.dtype), param.requires_grad)
        for name, param in model.named_parameters()
    ]


def digest_tree(data):
    return hashlib.sha256(json.dumps(summarize(data), allow_nan=False, sort_keys=True).encode()).hexdigest()


def state_signature(model):
    return {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "parameter_schema": digest_tree(shape_schema(model)),
        "state_key_order": list(model.state_dict()),
        "initial_bytes": digest_tree(model.state_dict()),
    }


def fixture(label, strategy, config, seed, recipe=None):
    return dict(label=label, strategy=strategy, config=config, seed=seed, recipe=recipe)


def model_for(item):
    import torch
    from arefn.experiments.models import make

    torch.manual_seed(item["seed"])
    conf = item["config"]
    return make(item["strategy"], conf["horizon"], conf["data"]["channels"], item["seed"])


def test_input(config, seed):
    import torch

    channels = config["data"]["channels"]
    generator = torch.Generator().manual_seed(seed)
    history = torch.randn(2, config["lookback"], channels, generator=generator) * 0.4
    return history, generator


def load_cross(path, device, config):
    import torch
    item = fixture("Cross-load Exchange", "ARefN", config, 123)
    model = model_for(item).to(device).eval()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    keys = model.load_state_dict(saved, strict=True)
    assert not keys.missing_keys and not keys.unexpected_keys
    x, _ = test_input(config, 972)
    with torch.no_grad():
        y = model(x.to(device))
    return {"strict": True, "after_load": digest_tree(model.state_dict()),
            "prediction": tensor_digest(y)}


def optimizer_fixture(item, model):
    from arefn.experiments.models import optimizer_for
    from scripts.fdam_new_benchmark.stage_b.optimizer import build_optimizer_and_scheduler

    if item["recipe"] is None:
        opt, scheduler = build_optimizer_and_scheduler("FDAM", model, item["config"]["optimizer_protocol"])
        names = {id(p): name for name, p in model.named_parameters()}
        groups = [[names[id(p)] for p in group["params"]] for group in opt.param_groups]
        clip = item["config"]["training"]["clip"]
    else:
        recipe = item["recipe"]
        opt, scheduler, groups = optimizer_for(
            model, recipe["training"], recipe["adam"], group_frozen=recipe["group_frozen"])
        clip = recipe["training"].get("gradient_clip_max_norm", item["config"]["training"]["clip"])
    return opt, scheduler, groups, clip


def eval_signature(item, device):
    import torch

    model = model_for(item).to(device).eval()
    x, _ = test_input(item["config"], 7001)
    x[1].fill_(0.125)
    with torch.no_grad():
        y, parts = model(x.to(device), return_components=True)
    gate = getattr(model, "gate", None)
    assert model.patchtst_forward_calls == 1
    if item["strategy"] == "ARefN":
        assert sum(x.numel() for x in gate.parameters()) == 350
        assert not any("revin" in type(layer).__name__.lower() for layer in model.patchtst.modules())
    assert torch.isfinite(y).all().item()
    return {
        "forward_calls": model.patchtst_forward_calls,
        "input_shape": list(x.shape), "prediction": tensor_digest(y),
        "component_hashes": summarize(parts),
    }


def snapshot_to_cpu(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: snapshot_to_cpu(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [snapshot_to_cpu(v) for v in value]
    return value


def compare_snapshot(expected, actual, prefix=""):
    import torch

    metrics = {"tensors": 0, "bitwise_tensors": 0, "max_abs": 0.0,
               "failures": [], "atol": 2e-6, "rtol": 2e-5}

    def compare(a, b, key):
        if torch.is_tensor(a):
            assert torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype, key
            metrics["tensors"] += 1
            if tensor_digest(a) == tensor_digest(b):
                metrics["bitwise_tensors"] += 1
                return
            if a.is_floating_point() and a.numel():
                delta = (a.double() - b.double()).abs().max().item()
                metrics["max_abs"] = max(metrics["max_abs"], delta)
                if not torch.allclose(a, b, atol=metrics["atol"], rtol=metrics["rtol"]):
                    metrics["failures"].append({"path": key, "max_abs": delta})
            else:
                metrics["failures"].append({"path": key})
        elif isinstance(a, Mapping):
            assert a.keys() == b.keys(), key
            for k in a:
                compare(a[k], b[k], f"{key}/{k}")
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), key
            for index, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{key}/{index}")
        else:
            assert a == b, key

    compare(expected, actual, prefix)
    return metrics


def training_signature(item, device, *, snapshot_dir=None, record=False):
    import torch
    from torch import nn

    model = model_for(item).to(device).train()
    config = item["config"]
    opt, scheduler, names, clip = optimizer_fixture(item, model)
    forecast_shape = (2, config["horizon"], config["data"]["channels"])
    dropout_events = []
    observer = []
    for layer in model.modules():
        if isinstance(layer, nn.Dropout) and layer.p > 0:
            observer.append(layer.register_forward_hook(
                lambda _, inp, out: dropout_events.append(bool(((inp[0] != 0) & (out == 0)).any().item()))
            ))
    snapshot_results = []
    batch_norm_names = {name for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm1d)}
    assert batch_norm_names and observer
    steps = []
    with torch.enable_grad():
        for index in range(3):
            history, rng = test_input(config, 8001+index)
            x = history.to(device).requires_grad_(True)
            y = torch.randn(forecast_shape, generator=rng).to(device)
            torch.manual_seed(9001+index)
            opt.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = (prediction - y).square().mean()
            assert torch.isfinite(loss).item()
            loss.backward()
            grads = {name: param.grad for name, param in model.named_parameters()}
            assert any(v is not None for v in grads.values())
            assert all(v is None or torch.isfinite(v).all().item() for v in grads.values())
            assert x.grad is not None and torch.isfinite(x.grad).all().item()
            grad_hash = digest_tree(grads)
            if snapshot_dir is not None:
                before_clip = snapshot_to_cpu(grads)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            before_rates = scheduler.get_last_lr()
            opt.step()
            scheduler.step()
            buffers = {name: value for name, value in model.named_buffers()
                       if name.rsplit(".", 1)[0] in batch_norm_names}
            counters = [v.item() for k,v in buffers.items() if k.endswith(".num_batches_tracked")]
            assert counters and all(v == index+1 for v in counters)
            if snapshot_dir is not None:
                raw = snapshot_to_cpu({
                    "prediction": prediction, "loss": loss, "input_gradient": x.grad,
                    "parameters_grad": before_clip,
                    "norm": norm, "batch_norm": buffers,
                    "optimizer": opt.state_dict(), "model": model.state_dict(),
                })
                name = hashlib.sha256(item["label"].encode()).hexdigest() + f".step{index+1}.pt"
                file = snapshot_dir / name
                if record:
                    torch.save(raw, file)
                else:
                    expected = torch.load(file, map_location="cpu", weights_only=True)
                    snapshot_results.append(compare_snapshot(expected, raw))
            steps.append({
                "step": index+1,
                "prediction": tensor_digest(prediction),
                "loss": tensor_digest(loss),
                "input_gradient": tensor_digest(x.grad),
                "all_parameter_gradients": grad_hash,
                "pre_clipping_gradient_norm": tensor_digest(norm),
                "batch_norm_buffers": digest_tree(buffers),
                "batch_norm_counters": counters,
                "optimizer_state": digest_tree(opt.state_dict()),
                "updated_model_state": digest_tree(model.state_dict()),
                "lr_used": before_rates, "lr_next": scheduler.get_last_lr(),
            })
    assert any(dropout_events)
    for observer_handle in observer:
        observer_handle.remove()
    model.eval()
    with torch.no_grad():
        fixed, _ = test_input(config, 9121)
        fixed = fixed.to(device)
        torch.manual_seed(113)
        first = model(fixed)
        torch.manual_seed(114)
        second = model(fixed)
        assert torch.equal(first, second)
    return {"optimizer_parameter_groups": names, "steps": steps,
            "dropout_training_zeroed_nonzero_activations": any(dropout_events),
            "batch_norm_module_count": len(batch_norm_names),
            "eval_no_dropout_seed_effect": True, "numeric_comparison": snapshot_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", required=True, choices=("historical", "official"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--state-from", type=Path)
    parser.add_argument("--state-to", type=Path)
    parser.add_argument("--training-snapshot-dir", type=Path)
    parser.add_argument("--cross-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    sys.path.insert(0, str(root))
    import torch
    import arefn
    from arefn.experiments.contracts import cell_config, read_cells

    assert Path(arefn.__file__).resolve().is_relative_to(root)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=args.device == "cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device == "cuda":
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device(args.device)
    task_configs = {p.stem: json.loads(p.read_text()) for p in sorted((root / "configs").glob("*.json"))}
    ex = task_configs["Exchange"]
    cross = {}
    if args.state_to:
        item = fixture("Cross-load Exchange", "ARefN", ex, 123)
        native = model_for(item).eval()
        torch.save(native.state_dict(), args.state_to)
        x, _ = test_input(ex, 972)
        with torch.no_grad():
            y = native.to(device)(x.to(device))
        cross["saved"] = {"strict": True, "after_load": digest_tree(native.state_dict()),
                          "prediction": tensor_digest(y)}
    if args.state_from:
        cross["loaded"] = load_cross(args.state_from, device, ex)
    report = {"role": args.role, "device": args.device, "torch": torch.__version__,
              "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "cross_load": cross}
    if not args.cross_only:
        cells = read_cells()
        assert len(cells["cells"]) == 237
        init = {}
        if device.type == "cpu":
            for name, config in task_configs.items():
                for seed in (42, 123, 999):
                    model = model_for(fixture(name, "ARefN", config, seed))
                    sig = state_signature(model)
                    assert sig["total_parameters"] == config["parameter_count"]
                    init[f"main/{name}/seed{seed}"] = dict(sig, post_init_rng=tensor_digest(torch.get_rng_state()))
            for row in cells["cells"]:
                config = cell_config(row)
                model = model_for(fixture(row["id"], row["strategy"], config, row["seed"]))
                sig = state_signature(model)
                if row["parameter_count"] is not None:
                    assert row["parameter_count"] == sig["total_parameters"], row["id"]
                init[f"ablation/{row['id']}"] = dict(sig, post_init_rng=tensor_digest(torch.get_rng_state()))
        fixtures = [fixture(f"main/{name}", "ARefN", config, 42)
                    for name, config in task_configs.items()]
        reps = {}
        for row in sorted(cells["cells"], key=lambda item: (
                item["dataset"] != "Exchange", task_configs[item["dataset"]]["data"]["channels"], item["seed"])):
            if row["strategy"] == "ARefN":
                continue
            label = f"ablation/{row['id']}"
            reps.setdefault(row["strategy"], fixture(
                label, row["strategy"], cell_config(row), row["seed"], cells["recipes"][row["recipe"]]))
        fixtures.extend(reps.values())
        report["initialization"] = init
        report["evaluation"] = {item["label"]: eval_signature(item, device) for item in fixtures}
        train = [fixture("main/Exchange/seed"+str(seed), "ARefN", ex, seed) for seed in (42, 123, 999)]
        train.extend(reps.values())
        report["training"] = {
            item["label"]: training_signature(
                item, device, snapshot_dir=args.training_snapshot_dir, record=args.role == "historical",
            )
            for item in train
        }
        if args.device == "cuda":
            report["allocated_mib"] = torch.cuda.max_memory_allocated() / (1024**2)
            report["reserved_mib"] = torch.cuda.max_memory_reserved() / (1024**2)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(args.role, args.device, "init", len(report.get("initialization",{})),
          "eval", len(report.get("evaluation",{})), "training", len(report.get("training",{})), flush=True)


if __name__ == "__main__":
    main()
