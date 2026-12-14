"""Validation-only P1 and residual-frequency replay with supplied frozen weights."""
import argparse
from contextlib import contextmanager
from hashlib import sha256 as digest
from io import BytesIO
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

from arefn.data import train_validation
from arefn.dataset_tools import task
from arefn.integrity import sha256
from baselines.Normalization.FDAM.v3.references import center_views
from . import frequency_math as fm, p1_math as pm
from .contracts import SEEDS, cases_for, csv_result, fresh_output, seal, verify
from .models import REFERENCES, make, state_sha

FROZEN = ("Learned", "TrainAverage", "Uniform Frozen", "Shuffled")
NATIVE_CONDITIONS = ("Learned", "StaticChannel", "TrainAverage", "Uniform", "Shuffled")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def slices(data, size, *, targets=False):
    if targets and data.mode != "validation":
        raise ValueError("Only Validation targets may be used")
    for i in range(0, len(data), size):
        origins = data.starts[i:i+size]
        histories = np.stack([data.values[o-336:o] for o in origins])
        labels = np.stack([data.values[o:o+data.geometry.horizon] for o in origins]) if targets else None
        if targets and origins[-1] + data.geometry.horizon > data.geometry.val_end:
            raise ValueError("Validation target exceeds its boundary")
        yield slice(i, i+len(origins)), torch.from_numpy(histories), labels


def load_checkpoint(case, strategy, weights_root):
    path = weights_root / case["checkpoint"]
    blob = path.read_bytes()
    check(digest(blob).hexdigest() == case["checkpoint_sha256"], "Frozen checkpoint SHA256 mismatch")
    payload = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    check(payload["identity"] == case["identity"] and payload["best"] == case["best"],
          "Frozen checkpoint embedded identity or Validation mismatch")
    torch.manual_seed(case["seed"])
    model = make(strategy, case["horizon"], case["channels"], case["seed"])
    expected = case.get("parameter_count") or case["identity"]["cell"]["analytic_parameter_count"]
    check(sum(p.numel() for p in model.parameters()) == expected, "Frozen parameter count drift")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model, path, state_sha(model.state_dict())


def verify_state(model, path, initial, case):
    check(initial == state_sha(model.state_dict()) and sha256(path) == case["checkpoint_sha256"],
          "Frozen model or checkpoint changed")


def check_replay(metrics, case):
    best = case["best"]
    check(metrics["elements"] == best["elements"], "Frozen full Validation element coverage differs")
    for key in ("mse", "mae"):
        check(abs(metrics[key]-best[key]) <= 1e-8 + 1e-6*abs(best[key]),
              f"Validation replay {case['dataset']}/S{case['seed']} {key}: {metrics[key]} != {best[key]}")


@contextmanager
def assigned_gate(model, weights):
    class AssignedGate(nn.Module):
        def forward_references(self, views):
            check(weights.shape == (views[0].shape[0], views[0].shape[2], 6), "Assigned Gate shape")
            return weights, torch.zeros_like(weights)
    original = model.gate
    check(not model.training and not any(p.requires_grad for p in model.parameters()), "Requires fully frozen eval model")
    try:
        model.gate = AssignedGate().eval()
        yield
    finally:
        model.gate = original


def weight_controls(train, validation):
    pm.validate_weights(train)
    pm.validate_weights(validation)
    check(train.shape[1:] == validation.shape[1:], "Channel/reference order drift")
    train_average = train.mean(0, dtype=np.float64).astype(np.float32)
    return train_average, pm.shuffle_indices(len(validation))


def stratified_metrics(sse, sae, horizon, groups):
    rows = [dict(feature="ALL",quartile="ALL",**pm.aggregate(sse,sae,horizon))]
    for i, name in enumerate(pm.FEATURES):
        for q in range(4):
            rows.append(dict(feature=name,quartile=q+1,**pm.aggregate(sse,sae,horizon,groups[...,i]==q)))
    return rows


def improvement(learned, control):
    return 100 * (control-learned) / control if learned is not None and control else None


def summary_tables(rows):
    table = []
    groups = {(r["condition"], r["feature"], r["quartile"]) for r in rows}
    for condition, feature, q in sorted(groups, key=lambda t: (t[0], t[1], str(t[2]))):
        selected = [r for r in rows if (r["condition"],r["feature"],r["quartile"]) == (condition,feature,q)]
        check({r["seed"] for r in selected} == set(SEEDS), "Incomplete three-seed metrics")
        row = dict(condition=condition, feature=feature, quartile=q)
        for metric in ("mse","mae"):
            scores = [r[metric] for r in selected if r[metric] is not None]
            check(len(scores) in (0,3), "Unequal stratum coverage by seed")
            row[metric+"_mean"] = mean(scores) if scores else None
            row[metric+"_sample_sd"] = stdev(scores) if scores else None
            learned = [r[metric] for r in rows if (r["condition"],r["feature"],r["quartile"]) == ("Learned",feature,q)
                       and r[metric] is not None]
            row[metric+"_learned_improvement_ratio_of_means_percent"] = improvement(mean(learned),mean(scores)) if scores and learned else None
        table.append(row)
    return table


def gate_description(weights, seed, split, role):
    entropy, top, ties = pm.gate_arrays(weights)
    avg = weights.mean(0, dtype=np.float64)
    sd = weights.std(0, ddof=1, dtype=np.float64)
    across = weights.std(1, ddof=1, dtype=np.float64).mean(0)
    global_rows = [dict(seed=seed,split=split,model=role,reference=r,mean_weight=float(avg[:,k].mean()),
                   mean_sample_sd=float(sd[:,k].mean()),
                   mean_within_origin_between_channel_sd=float(across[k]),
                   between_channel_sd_of_mean=float(avg[:,k].std(ddof=1)),top1_frequency=float((top==k).mean()),
                   mean_max_weight=float(weights.max(-1).mean(dtype=np.float64)),
                   mean_normalized_entropy=float(entropy.mean()),exact_top1_tie_rate=float(ties.mean()))
                   for k,r in enumerate(REFERENCES)]
    channel_rows = [dict(seed=seed,split=split,model=role,reference=r,channel=c,
                         mean_weight=float(avg[c,k]),sample_sd=float(sd[c,k]),
                         top1_frequency=float((top[:,c]==k).mean()),
                         mean_max_weight=float(weights[:,c].max(-1).mean(dtype=np.float64)),
                         mean_normalized_entropy=float(entropy[:,c].mean()),
                         exact_top1_tie_rate=float(ties[:,c].mean()))
                    for c in range(weights.shape[1]) for k,r in enumerate(REFERENCES)]
    return avg,global_rows,channel_rows


@torch.inference_mode()
def p1_replay(config, data_root, weights_root, out, cases):
    train, validation = train_validation(config, data_root)
    dataset, h, c = config["dataset"], config["horizon"], config["data"]["channels"]
    size = 8 if dataset == "Weather" else 4
    splits = (("TRAIN", train), ("VALIDATION", validation))
    feature_cache = {}
    for name, split in splits:
        check(split.starts == pm.origins(config["data"],h,name.title()), f"{name} origin coverage drift")
        np.save(out/f"{name}_ORIGINS.npy", np.fromiter(split.starts,np.int64))
        feature_cache[name] = np.lib.format.open_memmap(out/f"{name}_FEATURES.npy",mode="w+",dtype="float64",
                                                       shape=(len(split),c,4))
    validation_centers = np.lib.format.open_memmap(out/"VALIDATION_NATIVE_CENTERS.npy", mode="w+", dtype="float32",
                                                   shape=(len(validation),c,6))
    permutation = pm.shuffle_indices(len(validation))
    np.save(out/"SHUFFLED_ORIGIN_PERMUTATION.npy",permutation)
    data_rows, paired, gate_rows, channel_rows = [], [], [], []
    gate_means = {name: {} for name, _ in splits}
    for seed in SEEDS:
        learned = next(row for row in cases if (row["seed"],row["model"])==(seed,"FDAM"))
        static = next(row for row in cases if (row["seed"],row["model"])==(seed,"StaticChannel"))
        model, path, state = load_checkpoint(learned,"ARefN",weights_root)
        fixed, static_path, static_state = load_checkpoint(static,"StaticChannel_S1",weights_root)
        cache = {}
        for name, data in splits:
            cache[name] = np.lib.format.open_memmap(out/f"{name}_GATE_S{seed}.npy",mode="w+",dtype="float32",
                                                    shape=(len(data),c,6))
            for block, histories, _ in slices(data,size):
                low,_ = model.decomposition(histories)
                refs = model.reference_bank(low)
                cache[name][block] = model.gate.forward_references(center_views(low,refs))[0].numpy()
                if seed == SEEDS[0]:
                    feature_cache[name][block] = pm.features(histories.numpy(), low.numpy())
                    if name=="VALIDATION":
                        validation_centers[block] = torch.stack(refs,-1).squeeze(1).numpy()
            cache[name].flush()
            gate_means[name][seed], descr, descr_c = gate_description(cache[name],seed,name.title(),"FDAM")
            gate_rows.extend(descr)
            channel_rows.extend(descr_c)
            static_w = fixed.gate.logits.softmax(-1).numpy()
            _, descr, descr_c = gate_description(np.broadcast_to(static_w,(len(data),c,6)),seed,name.title(),"StaticChannel")
            gate_rows.extend(descr)
            channel_rows.extend(descr_c)
        train_avg, perm2 = weight_controls(cache["TRAIN"],cache["VALIDATION"])
        check(np.array_equal(permutation,perm2),"Shared permutation drift")
        np.save(out/f"TRAIN_AVERAGE_S{seed}.npy",train_avg)
        if seed == SEEDS[0]:
            thresholds = pm.train_thresholds(feature_cache["TRAIN"])
            groups = pm.strata(feature_cache["VALIDATION"], thresholds)
            np.save(out/"TRAIN_QUANTILE_THRESHOLDS.npy",thresholds)
            np.save(out/"VALIDATION_STRATA.npy",groups)
        entropy,_,_=pm.gate_arrays(cache["VALIDATION"])
        gate_by_stratum={}
        for index, feature in enumerate(pm.FEATURES):
            for q in range(4):
                mask=groups[...,index]==q
                values=dict(learned_mean_entropy=float(entropy[mask].mean()) if mask.any() else None)
                for k,reference in enumerate(REFERENCES):
                    values["learned_mean_weight_"+reference]=float(cache["VALIDATION"][...,k][mask].mean(dtype=np.float64)) if mask.any() else None
                gate_by_stratum[(feature,q+1)]=values
        base = {}
        for condition in NATIVE_CONDITIONS:
            arrays = [np.lib.format.open_memmap(out/f"{condition}_{suffix}_S{seed}.npy",mode="w+",dtype="float64",
                       shape=(len(validation),c)) for suffix in ("SSE","SAE")]
            for block, histories, targets in slices(validation,size,targets=True):
                count = len(histories)
                if condition == "StaticChannel":
                    prediction = fixed(histories)
                elif condition == "Learned":
                    prediction = model(histories)
                    if block.start == 0:
                        with assigned_gate(model,torch.from_numpy(np.array(cache["VALIDATION"][block]))):
                            check(torch.allclose(prediction,model(histories),atol=1e-8,rtol=1e-6),"Learned parity drift")
                else:
                    if condition == "TrainAverage":
                        w = np.broadcast_to(train_avg,(count,c,6)).copy()
                    elif condition == "Uniform":
                        w = np.full((count,c,6),1/6,dtype=np.float32)
                    else:
                        w = np.array(cache["VALIDATION"][permutation[block]])
                    pm.validate_weights(w)
                    with assigned_gate(model,torch.from_numpy(w)):
                        prediction = model(histories)
                for array, loss in zip(arrays, pm.loss_sums(prediction.numpy(),targets)):
                    array[block] = loss
            for array in arrays:
                array.flush()
            if condition in ("Learned","StaticChannel"):
                check_replay(pm.aggregate(*arrays,h), learned if condition=="Learned" else static)
            for row in stratified_metrics(*arrays,h,groups):
                key = (row["feature"],row["quartile"])
                row.update(gate_by_stratum.get(key,{}))
                if condition == "Learned":
                    base[key] = row
                else:
                    kind = "INDEPENDENT_RETRAIN_CONTROL" if condition=="StaticChannel" else "FROZEN_SAME_CHECKPOINT"
                    paired.append(dict(dataset=dataset,seed=seed,condition=condition,comparison_kind=kind,
                                  feature=key[0],quartile=key[1],elements=row["elements"],
                                  mse_gain_percent=improvement(base[key]["mse"],row["mse"]),
                                  mae_gain_percent=improvement(base[key]["mae"],row["mae"])))
                data_rows.append(dict(dataset=dataset,seed=seed,condition=condition,**row))
        verify_state(model,path,state,learned)
        verify_state(fixed,static_path,static_state,static)
    validation_centers.flush()
    for feature in feature_cache.values():
        feature.flush()
    csv_result(out/"VALIDATION_METRICS.csv",data_rows)
    csv_result(out/"PAIRED_CONTRASTS.csv",paired)
    csv_result(out/"THREE_SEED_METRICS.csv",summary_tables(data_rows))
    csv_result(out/"GATE_GLOBAL.csv",gate_rows)
    csv_result(out/"GATE_PER_CHANNEL_REFERENCE.csv",channel_rows)
    csv_result(out/"THREE_SEED_WEIGHT_DISTANCE.csv",[
        dict(split=split,**row) for split, means in gate_means.items() for row in pm.pairwise_seed_distance(means)])


def frequency_signals(target, full, main, residual, noresidual, historical):
    full, main, residual, noresidual, historical = (np.asarray(t,dtype=np.float64)
                                                    for t in (full,main,residual,noresidual,historical))
    check(np.allclose(full,main+residual,atol=1e-6,rtol=1e-6),"Forecast branch sum drift")
    delta = fm.correction(target,main,residual)
    check(np.allclose(delta,((main-target)**2-(full-target)**2).mean(1),atol=1e-6,rtol=1e-6),
          "Forecast residual correction drift")
    return {"FULL_ERROR":full-target,"NORESIDUAL_ERROR":noresidual-target,"MAIN_ERROR":main-target,
            "MAIN_OUTPUT":main,"RESIDUAL_OUTPUT":residual,"HISTORICAL_RESIDUAL":historical}


@torch.inference_mode()
def frequency_replay(config,data_root,weights_root,out,cases):
    _,validation = train_validation(config,data_root)
    dataset,h,c = config["dataset"],config["horizon"],config["data"]["channels"]
    check(validation.starts == pm.origins(config["data"],h,"Validation"),"Frequency origin coverage drift")
    np.save(out/"VALIDATION_ORIGINS.npy",np.fromiter(validation.starts,np.int64))
    rows, spectra, metrics = [], [], []
    for seed in SEEDS:
        cases2 = [next(r for r in cases if (r["seed"],r["role"]) == (seed,role)) for role in ("FDAM","NoResidual")]
        full,path,state = load_checkpoint(cases2[0],"ARefN",weights_root)
        independent,p2,s2 = load_checkpoint(cases2[1],"NoResidual_S1",weights_root)
        totals,bins,absolute = {},{},dict(FULL_ERROR=0.,NORESIDUAL_ERROR=0.)
        for _,x,y in slices(validation,8,targets=True):
            prediction,comp = full(x,return_components=True)
            signals = frequency_signals(y,prediction.numpy(),comp["y_base"].numpy(),comp["y_res"].numpy(),
                                        independent(x).numpy(),comp["x_res"].numpy())
            for name,signal in signals.items():
                totals[name] = totals.get(name,0) + fm.band_energy(signal).sum((0,1))
                length=signal.shape[1]
                fft=np.fft.rfft(signal,axis=1,norm="ortho")
                w=np.full(fft.shape[1],2.); w[0]=1.
                if length%2==0:
                    w[-1]=1.
                bins[name] = bins.get(name,0) + (abs(fft)**2*w[None,:,None]/length).sum((0,2))
                if name in absolute:
                    absolute[name] += float(abs(signal).sum())
        den = len(validation)*c
        for name,case in zip(absolute,cases2):
            row = dict(seed=seed,signal=name,mse=float(totals[name].sum()/den),mae=absolute[name]/(den*h),elements=den*h)
            check_replay(row,case)
            metrics.append(row)
        for name,energy in bins.items():
            length = 336 if name=="HISTORICAL_RESIDUAL" else h
            spectra.extend(dict(seed=seed,signal=name,frequency_bin=k,relative_nyquist=2*k/length,energy_mse=float(v/den))
                           for k,v in enumerate(energy))
        for name,ward in (("INDEPENDENT_RETRAIN_CONTROL","NORESIDUAL_ERROR"),("SAME_CHECKPOINT_MAIN_VS_FULL","MAIN_ERROR")):
            totals[name] = totals[ward]-totals["FULL_ERROR"]
        for name,numbers in totals.items():
            energy = numbers/den
            rows.extend(dict(dataset=dataset,horizon=h,seed=seed,signal=name,band=band,energy_mse=float(v),
                             total_energy_mse=float(energy.sum())) for band,v in zip(fm.BANDS,energy))
        verify_state(full,path,state,cases2[0])
        verify_state(independent,p2,s2,cases2[1])
    csv_result(out/"BAND_ENERGY.csv", rows)
    csv_result(out/"ERROR_OUTPUT_SPECTRA.csv", spectra)
    csv_result(out/"VALIDATION_REPLAY.csv", metrics)
    summary=[]
    for name in sorted({r["signal"] for r in rows}):
        for band in fm.BANDS:
            vals = [r["energy_mse"] for r in rows if r["signal"]==name and r["band"]==band]
            summary.append(dict(signal=name,band=band,energy_mean=mean(vals),energy_sample_sd=stdev(vals)))
    csv_result(out/"THREE_SEED_BANDS.csv",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("p1","frequency"))
    parser.add_argument("--dataset",required=True)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--weights-root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--confirm-validation-replay",action="store_true")
    args=parser.parse_args()
    if not args.confirm_validation_replay:
        parser.error("Explicit --confirm-validation-replay is required")
    binding = verify()
    _,cases = cases_for(args.mode,args.dataset)
    config = task(args.dataset)
    root,weights = args.data_root.resolve(strict=True),args.weights_root.resolve(strict=True)
    out=fresh_output(args.output,parents=(root,weights),reserve=(384 if args.mode=="p1" else 64)*1024**2)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    execute = p1_replay if args.mode=="p1" else frequency_replay
    execute(config,root,weights,out,cases)
    check(verify()==binding,"Binding drift during replay")
    seal(out,source_binding_sha256=binding,mode=args.mode,dataset=args.dataset,split="TRAIN_VALIDATION_ONLY",
         checkpoint_sha256=[case["checkpoint_sha256"] for case in cases],test_forwards=0,training_updates=0)


if __name__=="__main__":
    main()
