"""Frozen method-specific Stage-B optimizer construction; no model forward."""

from __future__ import annotations

import math


FDAM_SCOPES = (
    ("patchtst", "patchtst."),
    ("residual", "residual_branch."),
    ("gate", "gate."),
)


def partition_fdam_parameters(model):
    """Return four disjoint groups and a per-parameter audit for a direct FDAM model."""
    named = list(model.named_parameters())
    if not named or len({name for name, _ in named}) != len(named):
        raise RuntimeError("FDAM_EMPTY_OR_DUPLICATE_PARAMETER_NAMES")
    if len({id(parameter) for _, parameter in named}) != len(named):
        raise RuntimeError("FDAM_SHARED_PARAMETER_OBJECT_ACROSS_NAMES")
    groups = {name: [] for name, _ in FDAM_SCOPES}
    groups["remaining"] = []
    audit = []
    for name, parameter in named:
        if not parameter.requires_grad:
            continue
        matches = [label for label, prefix in FDAM_SCOPES if name.startswith(prefix)]
        if len(matches) > 1:
            raise RuntimeError("FDAM_PARAMETER_SCOPE_OVERLAP:" + name)
        label = matches[0] if matches else "remaining"
        groups[label].append(parameter)
        audit.append({"name": name, "group": label, "shape": tuple(parameter.shape),
                      "scalar_count": parameter.numel()})
    if any(not groups[name] for name in ("patchtst", "residual", "gate")):
        raise RuntimeError("FDAM_REQUIRED_PARAMETER_SCOPE_EMPTY")
    grouped = [parameter for group in groups.values() for parameter in group]
    trainable = [parameter for _, parameter in named if parameter.requires_grad]
    if len(grouped) != len(trainable) or {id(p) for p in grouped} != {id(p) for p in trainable}:
        raise RuntimeError("FDAM_PARAMETER_PARTITION_INCOMPLETE")
    if len({id(parameter) for parameter in grouped}) != len(grouped):
        raise RuntimeError("FDAM_PARAMETER_PARTITION_OVERLAP")
    gate_shapes = {item["name"]: item["shape"] for item in audit if item["group"] == "gate"}
    if gate_shapes != {"gate.conv.weight": (8, 6, 3), "gate.conv.bias": (8,),
                       "gate.head.weight": (6, 32), "gate.head.bias": (6,)}:
        raise RuntimeError("FDAM_ROUTER_SCOPE_OR_SHAPE_DRIFT")
    return groups, audit


def _require_equal(actual, expected, name):
    if isinstance(expected, float):
        if not math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-15):
            raise RuntimeError("TRAINING_RECIPE_DRIFT:" + name)
    elif actual != expected:
        raise RuntimeError("TRAINING_RECIPE_DRIFT:" + name)


def build_optimizer_and_scheduler(method, model, protocol):
    """Construct the frozen recipe after Stage-B's independent execution gate."""
    import torch

    recipes = protocol["training_recipes"]
    if method not in ("PatchTST", "FDAM"):
        raise ValueError("UNKNOWN_STAGE_B_METHOD:" + str(method))
    recipe = recipes[method]
    _require_equal(recipe["optimizer"], "Adam", "optimizer")
    _require_equal(recipe["weight_decay"], 1e-4, "weight_decay")
    _require_equal(recipe["batch_size"], 64, "batch_size")
    _require_equal(recipe["max_epochs"], 50, "max_epochs")
    _require_equal(recipe["scheduler"], "MultiStepLR", "scheduler")
    _require_equal(recipe["scheduler_milestones"], [1, 25], "scheduler_milestones")
    _require_equal(recipe["scheduler_gamma"], 0.5, "scheduler_gamma")
    _require_equal(recipe["gradient_clip_max_norm"], 5.0, "gradient_clip_max_norm")
    _require_equal(recipe["early_stopping"], False, "early_stopping")
    _require_equal(recipe["validation_selection"], "MINIMUM_GLOBAL_ELEMENTWISE_VALIDATION_MSE",
                   "validation_selection")
    _require_equal(recipe["seed"], 42, "seed")
    if method == "PatchTST":
        _require_equal(recipe["recipe_id"], "PATCHTST_CANONICAL_V1", "PatchTST_recipe_id")
        _require_equal(recipe["learning_rate"], 3e-4, "PatchTST_learning_rate")
        named = list(model.named_parameters())
        trainable = [parameter for _, parameter in named if parameter.requires_grad]
        if not trainable or len({id(p) for p in trainable}) != len(trainable):
            raise RuntimeError("PATCHTST_PARAMETER_IDENTITY_INVALID")
        optimizer = torch.optim.Adam(trainable, lr=float(recipe["learning_rate"]),
                                     weight_decay=float(recipe["weight_decay"]))
    else:
        _require_equal(protocol["recipe_status"], "FROZEN", "recipe_status")
        _require_equal(protocol["recipe_id"], "FDAM_STAGEB_RECIPE_V1", "protocol_recipe_id")
        _require_equal(protocol["source_recipe"], "G100_R20_P10", "source_recipe")
        _require_equal(recipe["recipe_id"], "FDAM_STAGEB_RECIPE_V1", "FDAM_recipe_id")
        _require_equal(recipe["source_recipe"], "G100_R20_P10", "FDAM_source_recipe")
        for key, value in (("G", 1e-4), ("R", 2.0), ("P", 1.0)):
            _require_equal(recipe[key], value, key)
        expected_lrs = {"patchtst": 1e-4, "residual": 2e-4,
                        "gate": 1e-4, "remaining": 1e-4}
        for name, expected in expected_lrs.items():
            _require_equal(recipe["parameter_groups"][name]["lr"], expected, name + "_lr")
        groups, _ = partition_fdam_parameters(model)
        optimizer = torch.optim.Adam([
            {"params": groups[name], "lr": expected_lrs[name],
             "weight_decay": float(recipe["weight_decay"])}
            for name in ("patchtst", "residual", "gate", "remaining")],
            lr=float(recipe["G"]), weight_decay=float(recipe["weight_decay"]))
        if len(optimizer.param_groups) != 4:
            raise RuntimeError("FDAM_OPTIMIZER_GROUP_COUNT_DRIFT")
        for group, name in zip(optimizer.param_groups,
                               ("patchtst", "residual", "gate", "remaining")):
            _require_equal(group["lr"], expected_lrs[name], name + "_optimizer_lr")
            _require_equal(group["weight_decay"], 1e-4, name + "_optimizer_wd")
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=recipe["scheduler_milestones"],
        gamma=float(recipe["scheduler_gamma"]))
    return optimizer, scheduler
