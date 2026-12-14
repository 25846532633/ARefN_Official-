"""Evaluate a locally selected checkpoint under an independent reproduction identity."""
import argparse
from hashlib import sha256 as digest
from io import BytesIO
import json
import math
from pathlib import Path

import torch

from .data import geometry, test_after_durable_claim
from .dataset_tools import artifact, require_safe_output, task
from .experiments.contracts import cell_config, select_cell, verify as verify_experiments
from .experiments.models import make
from .integrity import ROOT, _sync_directory, read_json, sha256, verify_sources, write_json
from .runner import _identity, _loader, _lock, _model, _setup, epoch_metrics, frozen_checkpoints

KIND = "INDEPENDENT_REPRODUCTION_TEST"
OUTPUT_NAME = "independent_reproduction_test"
MANIFEST = ROOT / "PUBLIC_EVALUATION_BINDING.json"


def verify_extension():
    extension = read_json(MANIFEST)
    if extension["contract"] != "AREFN_OFFICIAL_PATCHTST_EVALUATION_V1":
        raise ValueError("Independent reproduction binding identity mismatch")
    for relative, expected in extension["files"].items():
        file = ROOT / relative
        if not file.resolve().is_relative_to(ROOT) or sha256(file) != expected:
            raise ValueError(f"Independent reproduction source drift: {relative}")
    return sha256(MANIFEST)


def canonical_sha(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return digest(data).hexdigest()


def validate_metrics(item, windows, config):
    batch = config["training"]["batch_size"]
    if (item["elements"] != windows*config["horizon"]*config["data"]["channels"]
            or item["batches"] != (windows+batch-1)//batch):
        raise ValueError("Prediction element or batch coverage differs from the frozen geometry")
    if not all(math.isfinite(item[m]) and item[m]>=0 for m in ("mse","mae")):
        raise ValueError("Invalid recorded MSE or MAE")


def check_selection(history, selected, replay, config):
    g = geometry(config)
    train, val = (len(g.target_starts(mode)) for mode in ("train","validation"))
    if len(history) != config["training"]["epochs"]:
        raise ValueError("Independent Test requires the full frozen epoch history")
    best = None
    for epoch, row in enumerate(history,1):
        if row["epoch"]!=epoch:
            raise ValueError("Noncontiguous epoch history")
        validate_metrics(row["train"],train,config)
        validate_metrics(row["validation"],val,config)
        if best is None or row["validation"]["mse"] < best["mse"]:
            best = dict(row["validation"],epoch=epoch)
        if row["best_epoch"]!=best["epoch"]:
            raise ValueError("Invalid per-epoch best selection")
    if selected!=best:
        raise ValueError("Checkpoint is not the earliest minimum Validation MSE")
    validate_metrics(replay,val,config)
    if any(abs(replay[m]-best[m])>1e-10 for m in ("mse","mae")):
        raise ValueError("Recorded Validation replay disagrees with the selection")


def ablation_selection(run, cell, binding):
    complete = read_json(run/"COMPLETE.json")
    if (complete.get("status"),complete.get("mode"),complete.get("experiment_binding_sha256")) != (
            "TRAIN_VALIDATION_COMPLETE","G3B_ABLATION_TRAIN_VALIDATION",binding):
        raise ValueError("A sealed release ablation Train/Validation run is required")
    selected_file = "ABLATION_VALIDATION_SELECTED.json"
    checkpoint = "ablation_validation_selected.pt"
    required = ("ABLATION_STARTED.json","EPOCH_HISTORY.json",selected_file,checkpoint)
    hash_map = complete["files_sha256"]
    for name in required[:-1]:
        if sha256(run/name)!=hash_map.get(name):
            raise ValueError(f"Sealed ablation receipt drift: {name}")
    selected = read_json(run/selected_file)
    started = read_json(run/"ABLATION_STARTED.json")
    if (started["cell"]!=cell or selected["cell"]!=cell or started["binding"]!=binding
            or started["formal_test_eligible"] is not False or selected["formal_test_eligible"] is not False):
        raise ValueError("Ablation cell or training binding mismatch")
    expected = dict(cell=cell,experiment_binding_sha256=binding,best=selected["best"],formal_test_eligible=False)
    return selected,expected,checkpoint,hash_map[checkpoint]


def default_selection(run, config, config_path, binding, seed):
    if (run.name,run.parent.name)!=(f"S{seed}",config["dataset"]):
        raise ValueError("Expected the release training root followed by dataset/S<seed>")
    freezes=frozen_checkpoints(config,run.parent,config_path,binding)
    selected=dict(freezes[seed],replay=freezes[seed]["validation_replay"])
    if read_json(run/"TRAIN_STARTED.json")!=_identity(config_path,binding,seed):
        raise ValueError("Release training start identity mismatch")
    payload=dict(identity=selected["identity"],best=selected["best"])
    return selected,payload,"best.pt",selected["checkpoint_sha256"]


def evaluate(*, run, source_root, configuration, training_binding, seed, selection, model_factory,
             model_id, device, extension_binding, verify_training_binding,
             ablation_recipe=None, reserve_default=False):
    # Shared with the frozen default runner to serialize both release entry points.
    # The public CLI has already disallowed source and protected research directories.
    output=run/OUTPUT_NAME
    with _lock(run):
        if verify_training_binding() != training_binding:
            raise ValueError("Train/Validation source binding changed before Test")
        if output.exists() or output.is_symlink() or any(
                (run/name).exists() or (run/name).is_symlink() for name in ("TEST_CLAIM.json","TEST_RESULT.json","SMOKE_RESULT.json")):
            raise FileExistsError("This training run already has a Test attempt or is a smoke run")
        selected, expected, checkpoint, checkpoint_digest=selection()
        check_selection(read_json(run/"EPOCH_HISTORY.json"),selected["best"],selected["replay"],configuration)
        blob=(run/checkpoint).read_bytes()
        if digest(blob).hexdigest()!=checkpoint_digest:
            raise ValueError("Selected checkpoint SHA256 does not match the training receipt")
        payload=torch.load(BytesIO(blob),map_location="cpu",weights_only=True)
        if any(payload.get(k)!=v for k,v in expected.items()):
            raise ValueError("Selected checkpoint embedded identity or Validation record differs")
        _setup(seed,configuration,device)
        model=model_factory().to(device)
        count=sum(p.numel() for p in model.parameters())
        if count!=selected.get("parameter_count",count):
            raise ValueError("Model parameter count drift")
        model.load_state_dict(payload["state_dict"],strict=True)
        model.eval().requires_grad_(False)
        source,expected_source=artifact(configuration,source_root)
        if sha256(source)!=expected_source:
            raise ValueError("Frozen dataset SHA256 does not match")
        identity=dict(kind=KIND,model=model_id,dataset=configuration["dataset"],lookback=configuration["lookback"],
                      horizon=configuration["horizon"],seed=seed,data_sha256=expected_source,
                      configuration_sha256=canonical_sha(configuration),
                      ablation_recipe_sha256=None if ablation_recipe is None else canonical_sha(ablation_recipe),
                      training_binding_sha256=training_binding,
                      reproduction_binding_sha256=extension_binding,checkpoint_sha256=checkpoint_digest,
                      selected_epoch=selected["best"]["epoch"],historical_formal_test_eligible=False,
                      smoke_test=False,test_device=str(device),torch=str(torch.__version__))
        output.mkdir(exist_ok=False)
        _sync_directory(run)
        if reserve_default:
            # The old release-only test sees this exclusion marker and stops.
            # Its distinct status cannot authorize the historical or current decoder.
            write_json(run/"TEST_CLAIM.json",dict(status="RESERVED_BY_INDEPENDENT_REPRODUCTION",
                       kind=KIND,historical_formal_test_eligible=False),exclusive=True)
        claim=output/"INDEPENDENT_TEST_CLAIM.json"
        write_json(claim,dict(status="TEST_RUNNING",identity=identity),exclusive=True)
        try:
            heldout=test_after_durable_claim(configuration,source_root,claim,identity)
            g=geometry(configuration)
            starts=range(g.val_end,g.total-g.horizon+1)
            if heldout.starts!=starts or not starts:
                raise ValueError("Independent Test does not have the full chronological origin range")
            result=epoch_metrics(model,_loader(heldout,configuration),device,configuration)
            validate_metrics(result,len(starts),configuration)
            if verify_extension()!=extension_binding or verify_training_binding()!=training_binding:
                raise ValueError("Source binding changed during independent Test")
            result=dict(identity=identity,status="COMPLETE",metrics=result,origins=len(starts),
                        first_origin=starts.start,last_origin=starts[-1],
                        metric_coordinates="TRAIN_STANDARDIZED",aggregation="GLOBAL_PREDICTION_ELEMENTS",
                        validation_selection=selected["best"])
            write_json(output/"INDEPENDENT_TEST_RESULT.json",result,exclusive=True)
            return result
        except BaseException:
            write_json(output/"INDEPENDENT_TEST_FAILED.json",dict(identity=identity,status="FAILED_CLAIM_RETAINED"),
                       exclusive=True)
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    identity=parser.add_mutually_exclusive_group(required=True)
    identity.add_argument("--cell",help="Frozen G3B ablation cell ID")
    identity.add_argument("--dataset",choices=sorted(p.stem for p in (ROOT/"configs").glob("*.json")))
    parser.add_argument("--seed",type=int,choices=(42,123,999),help="Required for a default ARefN run")
    parser.add_argument("--run-dir",type=Path,required=True,help="Completed standalone Train/Validation run")
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--confirm-independent-test",action="store_true")
    args=parser.parse_args()
    if not args.confirm_independent_test:
        parser.error("Explicit --confirm-independent-test is required")
    if (args.cell is None) != (args.seed is not None):
        parser.error("Supply --seed with --dataset only")
    run=require_safe_output(args.run_dir)
    data=args.data_root.resolve(strict=True)
    if (not run.is_dir() or not data.is_dir() or run.is_relative_to(data)
            or data.is_relative_to(run) or run.is_relative_to(ROOT)):
        parser.error("Use a standalone training output directory outside the data and source trees")
    device=torch.device(args.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and
            (torch.cuda.device_count()!=1 or device.index not in (None,0))):
        parser.error("Use CPU or expose exactly one CUDA device")
    extension=verify_extension()
    ablation_recipe=None
    if args.cell:
        verifier=verify_experiments
        binding=verifier()
        cell,ablation_recipe=select_cell(args.cell)
        config=cell_config(cell)
        seed=cell["seed"]
        selection=lambda: ablation_selection(run,cell,binding)
        factory=lambda: make(cell["strategy"],cell["horizon"],config["data"]["channels"],seed)
        ident=dict(strategy=cell["strategy"],cell=cell["id"])
    else:
        verifier=verify_sources
        binding=verifier()
        config_path=ROOT/"configs"/f"{args.dataset}.json"
        config=task(args.dataset)
        seed=args.seed
        selection=lambda: default_selection(run,config,config_path,binding,seed)
        factory=lambda: _model(config,device)
        ident=dict(strategy="ARefN",variant=config["model"])
    result=evaluate(run=run,source_root=data,configuration=config,training_binding=binding,seed=seed,
                    selection=selection,model_factory=factory,model_id=ident,device=device,
                    extension_binding=extension,verify_training_binding=verifier,ablation_recipe=ablation_recipe,
                    reserve_default=args.cell is None)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
