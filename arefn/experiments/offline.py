"""Reference geometry and center displacement on bound P1 caches."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from arefn.data import train_validation
from arefn.dataset_tools import task
from arefn.integrity import read_json, sha256
from . import p1_math as pm, p2_math as geo
from .contracts import SEEDS, cases_for, csv_result, fresh_output, seal, verify
from .replay import check, improvement, slices


class P1Cache:
    def __init__(self, directory, dataset, bundle, cases, binding):
        self.directory = directory
        if (directory/"OUTPUT_BINDING.json").exists():
            archive = bundle["archived_caches"][dataset]
            check(sha256(directory/"OUTPUT_BINDING.json") == archive["binding"], "Archived P1 manifest does not match")
            self.hashes = archive["sha256"]
            self.origin = archive["binding"]
        else:
            manifest = read_json(directory/"COMPLETE.json")
            check(manifest["mode"]=="p1" and manifest["dataset"]==dataset
                  and manifest["source_binding_sha256"]==binding and manifest["test_forwards"]==0
                  and manifest["checkpoint_sha256"]==[c["checkpoint_sha256"] for c in cases],
                  "P1 cache scope or source mismatch")
            self.hashes = manifest["files_sha256"]
            self.origin = sha256(directory/"COMPLETE.json")

    def array(self, name):
        path = self.directory / f"{name}.npy"
        check(sha256(path) == self.hashes[path.name], f"P1 cache hash mismatch: {name}")
        return np.load(path, mmap_mode="r", allow_pickle=False)


def reconstruct(split, name, cache, thresholds, batch_size):
    origins = cache.array(f"{name}_ORIGINS")
    geo.validate_origins(origins,split.starts)
    n,c = len(origins),split.values.shape[1]
    sealed = cache.array(f"{name}_FEATURES")
    check(sealed.shape==(n,c,4),"P1 feature shape drift")
    center = np.empty((n,c,6),dtype="float32")
    low_std = np.empty((n,c))
    rebuilt = np.empty_like(sealed)
    for block, x, _ in slices(split,batch_size):
        low = geo.ma25(x.numpy())
        center[block] = geo.centers(low)
        low_std[block] = low.std(1,dtype=np.float64)
        rebuilt[block] = geo.history_features(x.numpy(),low)
    groups = cache.array("VALIDATION_STRATA") if name=="VALIDATION" else pm.strata(sealed,thresholds)
    diagnostics=geo.strata_reconstruction_diagnostic(sealed,rebuilt,thresholds,groups)
    geo.enforce_strata_policy(name,diagnostics)
    if name=="TRAIN":
        check(np.array_equal(pm.train_thresholds(sealed),thresholds),"Sealed Train threshold drift")
        check(np.allclose(pm.train_thresholds(rebuilt),thresholds,atol=1e-6,rtol=1e-6),"Rebuilt Train threshold drift")
    return origins,center,low_std,groups,diagnostics


def geometry_tables(mu, train_scale, hist_std, train_columns):
    distances,spectra = [],[]
    for norm in ("raw","train_std","history_low_std"):
        for i,j in geo.PAIRS:
            d=geo.pair_distance(mu,i,j,norm,train_scale,hist_std)
            label=dict(normalization=norm,reference_i=geo.REFERENCES[i],reference_j=geo.REFERENCES[j])
            for c in range(mu.shape[1]):
                distances.append(dict(label,channel=c,**geo.describe(d[:,c])))
            distances.append(dict(label,channel="ALL_ELEMENTWISE",**geo.describe(d)))
    for c in range(mu.shape[1]):
        s,_=geo.spectrum(mu[:,c,1:],train_columns[0][c],train_columns[1][c])
        for k in range(5):
            spectra.append(dict(channel=c,component=k+1,status=s["status"],
                         singular_value=s["singular_values"][k] if s["singular_values"] is not None else None,
                         energy_fraction=s["energy_fractions"][k] if s["energy_fractions"] is not None else None,
                         effective_rank=s["effective_rank"],numerical_rank=s["numerical_rank"],
                         train_constant_columns=";".join(geo.REFERENCES[j+1] for j in range(5) if train_columns[1][c,j]==0)))
    return distances,spectra


def state_table(spreads,groups):
    rows = []
    for fi,feature in enumerate(geo.FEATURES):
        for q in range(4):
            mask = groups[...,fi]==q
            for ni,norm in enumerate(("train_std","history_low_std")):
                for bi,scope in enumerate(geo.BANK_SCOPES):
                    response = spreads[...,ni,bi]
                    channel_means=[float(response[:,c][mask[:,c]].mean()) for c in range(mask.shape[1]) if mask[:,c].any()]
                    rows.append(dict(feature=feature,quartile=q+1,normalization=norm,bank_scope=scope,
                        origin_coverage=int(mask.any(1).sum()),channel_coverage=len(channel_means),
                        channel_macro_mean=mean(channel_means) if channel_means else None,
                        origin_channel_fraction=float(mask.mean()),**geo.describe(response[mask])))
    return rows


def associations(cache, split, origins, centers, low_sd, spread, horizon):
    records=[]
    for seed in SEEDS:
        weights=cache.array(f"{split}_GATE_S{seed}")
        geo.aligned_gate(weights,origins,origins,centers.shape[1])
        effective=(centers.astype(np.float64)*weights).sum(-1)
        response=dict(gate_normalized_entropy=geo.entropy(weights),combined_center=effective,
                      combined_center_over_history_std=effective/np.maximum(low_sd,geo.FLOOR))
        if split=="VALIDATION":
            for condition in pm.CONDITIONS:
                a,b=[cache.array(f"{condition}_{k}_S{seed}") for k in ("SSE","SAE")]
                check(a.shape==b.shape==centers.shape[:2],"P1 loss array origin/channel alignment")
                pm.aggregate(a,b,horizon)
                response[condition+"_mse"] = a/horizon
                response[condition+"_mae"] = b/horizon
        for key,array in response.items():
            for ni,norm in enumerate(("train_std","history_low_std")):
                for bi,scope in enumerate(geo.BANK_SCOPES):
                    for c in range(centers.shape[1]):
                        r=geo.spearman(spread[:,c,ni,bi],array[:,c])
                        records.append(dict(split=split,seed=seed,channel=c,normalization=norm,
                                            bank_scope=scope,response=key,spearman=r))
    return records


def association_summaries(records):
    keyed=defaultdict(list)
    for r in records:
        key=(r["split"],r["normalization"],r["bank_scope"],r["response"],r["seed"])
        keyed[key].append(r["spearman"])
    channel_summary=[]
    crossed=defaultdict(list)
    for key,rows in sorted(keyed.items()):
        good=[x for x in rows if x is not None]
        name=dict(zip(("split","normalization","bank_scope","response","seed"),key))
        macro=mean(good) if good else None
        channel_summary.append(dict(name,total_channels=len(rows),valid_channels=len(good),
                                    channel_mean_r=macro,channel_median_r=median(good) if good else None))
        if macro is not None:
            crossed[key[:-1]].append(macro)
    seed_summary=[]
    for key in sorted({k[:-1] for k in keyed}):
        data=crossed[key]
        name=dict(zip(("split","normalization","bank_scope","response"),key))
        seed_summary.append(dict(name,n_seeds=len(data),mean=mean(data) if data else None,
                                 sample_sd=stdev(data) if len(data)>1 else None))
    return channel_summary,seed_summary


def geometry_run(config, train, validation, cache, output):
    h=config["horizon"]
    train_scale=train.values[:train.geometry.train_end].std(0,dtype=np.float64)
    columns=None
    distances,spectra,states,correlations,diags=[],[],[],[],[]
    thresholds=cache.array("TRAIN_QUANTILE_THRESHOLDS")
    for split,data in (("TRAIN",train),("VALIDATION",validation)):
        origins,mu,low_std,groups,diag=reconstruct(data,split,cache,thresholds,8 if config["dataset"]=="Weather" else 4)
        if split=="TRAIN":
            columns=geo.train_standardization(mu)
        d,s=geometry_tables(mu,train_scale,low_std,columns)
        distances.extend(dict(split=split,**r) for r in d)
        spectra.extend(dict(split=split,**r) for r in s)
        spread=np.empty(mu.shape[:2]+(2,3),dtype=np.float64)
        geo.fill_disagreement(mu,train_scale,low_std,spread,256)
        check(np.allclose(spread[...,0],(2*spread[...,1]+spread[...,2])/3,atol=1e-12,rtol=1e-12),
              "Disagreement scope algebra")
        states.extend(dict(split=split,**r) for r in state_table(spread,groups))
        correlations.extend(associations(cache,split,origins,mu,low_std,spread,h))
        diags.append(dict(split=split,**diag))
    channels,seeds=association_summaries(correlations)
    for name,rows in (
        ("CENTER_PAIR_DISTANCES",distances),("FIVE_CENTER_SPECTRA",spectra),("STATE_DIVERSITY",states),
        ("DIVERSITY_ASSOCIATIONS",correlations),("ASSOCIATIONS_CHANNEL_SUMMARY",channels),
        ("ASSOCIATIONS_THREE_SEED",seeds),("STRATA_RECONSTRUCTION_DIAGNOSTICS",diags)):
        csv_result(output/f"{name}.csv",rows)


def displacement_terms(centers, learned, control):
    centers,learned,control=(np.asarray(x,dtype=np.float64) for x in (centers,learned,control))
    pm.validate_weights(learned)
    pm.validate_weights(np.broadcast_to(control,learned.shape))
    check(centers.shape==learned.shape and np.isfinite(centers).all(),"Native center alignment")
    delta=learned-control
    tv=abs(delta).sum(-1)/2
    shift=abs((delta*centers).sum(-1))
    span=np.ptp(centers,axis=-1)
    rounding=abs(delta.sum(-1))*abs(centers).max(-1)
    check(np.all(shift<=span*tv+rounding+1e-12),"Center displacement bound")
    return tv,shift,span


def displacement_run(config, validation, cache, output):
    import torch
    torch.set_num_threads(1)
    from baselines.Normalization.FDAM.v3.decomposition import MovingAverageDecomposition
    from baselines.Normalization.FDAM.v3.references import StatisticalReferenceBank
    h=config["horizon"]
    origins=cache.array("VALIDATION_ORIGINS")
    geo.validate_origins(origins,validation.starts)
    splitter,bank=MovingAverageDecomposition(25),StatisticalReferenceBank()
    reconstructed=np.empty((len(validation),config["data"]["channels"],6),dtype=np.float32)
    with torch.inference_mode():
        for block,x,_ in slices(validation,64):
            reconstructed[block]=torch.stack(bank(splitter(x)[0]),-1).squeeze(1).numpy()
    strata=cache.array("VALIDATION_STRATA")[...,0]
    rows,by_strata=[],[]
    for seed in SEEDS:
        learned=cache.array(f"VALIDATION_GATE_S{seed}")
        base=cache.array(f"Learned_SSE_S{seed}")
        for name,control in (("TrainAverage",cache.array(f"TRAIN_AVERAGE_S{seed}")),("Uniform",np.ones(6)/6)):
            tv,shift,span=displacement_terms(reconstructed,learned,control)
            control_sse=cache.array(f"{name}_SSE_S{seed}")
            check(base.shape==control_sse.shape==shift.shape==strata.shape,"P1 loss or strata alignment")
            diff=(control_sse-base)/h
            ratios=np.divide(shift,span,out=np.zeros_like(shift),where=span>1e-12)
            q=float(np.quantile(tv,.75))
            big=tv>=q
            by_channel=[geo.spearman(shift[:,c],diff[:,c]) for c in range(shift.shape[1])]
            by_channel=[r for r in by_channel if r is not None]
            label=dict(dataset=config["dataset"],horizon=h,seed=seed,comparison=name)
            rows.append(dict(label,mean_weight_tv=float(tv.mean()),mean_abs_center_shift=float(shift.mean()),
                mean_center_shift_share_of_span=float(ratios.mean()),weight_tv_quartile3=q,
                upper_tv_quartile_pairs=int(big.sum()),upper_tv_mean_abs_center_shift=float(shift[big].mean()),
                upper_tv_near_equal_centers_fraction=float((ratios[big]<.01).mean()),
                rho_weight_tv_vs_center_shift=geo.spearman(tv.ravel(),shift.ravel()),
                rho_center_shift_vs_loss_improvement=geo.spearman(shift.ravel(),diff.ravel()),
                channel_median_rho_center_vs_loss=median(by_channel) if by_channel else None))
            for k in range(4):
                mask=strata==k
                by_strata.append(dict(label,quartile=k+1,origin_channels=int(mask.sum()),
                    abs_center_shift=float(shift[mask].mean()) if mask.any() else None,
                    learned_mse_gain_percent=improvement(float(base[mask].sum()),float(control_sse[mask].sum()))))
    csv_result(output/"WEIGHT_CENTER_LINK.csv",rows)
    csv_result(output/"CENTER_DISPLACEMENT_STRATA.csv",by_strata)
    results=[]
    for name in ("TrainAverage","Uniform"):
        selection=[r for r in rows if r["comparison"]==name]
        for column in ("mean_abs_center_shift","rho_weight_tv_vs_center_shift",
                       "rho_center_shift_vs_loss_improvement","channel_median_rho_center_vs_loss"):
            vals=[r[column] for r in selection if r[column] is not None]
            results.append(dict(comparison=name,metric=column,mean=mean(vals) if vals else None,
                                sample_sd=stdev(vals) if len(vals)>1 else None))
    csv_result(output/"CENTER_DISPLACEMENT_THREE_SEED.csv",results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("geometry","displacement"))
    parser.add_argument("--dataset",required=True,choices=("Weather","KDD18"))
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--p1-cache",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    binding=verify()
    config=task(args.dataset)
    bundle,cases=cases_for("p1",args.dataset)
    root=args.data_root.resolve(strict=True)
    cached=args.p1_cache.resolve(strict=True)
    cache=P1Cache(cached,args.dataset,bundle,cases,binding)
    output=fresh_output(args.output,parents=(root,cached),reserve=128*1024**2)
    train,val=train_validation(config,root)
    if args.mode=="geometry":
        geometry_run(config,train,val,cache,output)
    else:
        displacement_run(config,val,cache,output)
    check(verify()==binding,"G3B binding drift")
    seal(output,mode=args.mode,dataset=args.dataset,p1_cache_manifest_sha256=cache.origin,
         test_forwards=0,training_updates=0,source_binding_sha256=binding)


if __name__=="__main__":
    main()
