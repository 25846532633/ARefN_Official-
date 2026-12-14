"""Array-only contracts; synthetic fixtures can exercise these without inference."""
import numpy as np

FEATURES = ('recent96_allmean_shift', 'historical_half_mean_shift',
            'historical_half_std_shift', 'local_global_scale_ratio')
CONDITIONS = ('Learned', 'TrainAverage', 'Uniform', 'Shuffled', 'StaticChannel')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def origins(source, horizon, mode):
    if mode == 'Train':
        start, stop = 336, source['train_end'] - horizon + 1
    elif mode == 'Validation':
        start, stop = source['train_end'], source['val_end'] - horizon + 1
    else:
        raise ValueError('ONLY_TRAIN_VALIDATION_ALLOWED')
    require(start < stop and stop - 1 + horizon <=
            (source['train_end'] if mode == 'Train' else source['val_end']), 'ORIGIN_COVERAGE')
    return range(start, stop)


def validate_weights(weights):
    require(weights.ndim == 3 and weights.shape[-1] == 6, 'WEIGHT_SHAPE_N_C_6')
    require(np.isfinite(weights).all() and np.all(weights >= 0) and np.all(weights <= 1),
            'WEIGHT_FINITE_NONNEGATIVE')
    require(np.allclose(weights.sum(-1,dtype=np.float64),1,atol=2e-6,rtol=0), 'WEIGHT_SIMPLEX')


def features(raw, low):
    require(raw.shape == low.shape and raw.ndim == 3 and raw.shape[1] == 336,
            'HISTORY_FEATURE_INPUT_336')
    require(np.isfinite(raw).all() and np.isfinite(low).all(),'FEATURE_FINITE_HISTORY')
    raw = np.asarray(raw,dtype=np.float64); low = np.asarray(low,dtype=np.float64)
    scale_low = np.maximum(low.std(axis=1,ddof=0),1e-5)
    scale_raw = np.maximum(raw.std(axis=1,ddof=0),1e-5)
    return np.stack((abs(low[:,-96:].mean(1)-low.mean(1))/scale_low,
                     abs(raw[:,168:].mean(1)-raw[:,:168].mean(1))/scale_raw,
                     abs(raw[:,168:].std(1,ddof=0)-raw[:,:168].std(1,ddof=0))/scale_raw,
                     low[:,-96:].std(1,ddof=0)/scale_low),axis=-1)


def train_thresholds(train_features):
    require(train_features.ndim == 3 and train_features.shape[-1] == len(FEATURES) and
            len(train_features)>1 and np.isfinite(train_features).all(), 'TRAIN_QUANTILE_INPUT')
    return np.moveaxis(np.quantile(train_features,[.25,.5,.75],axis=0,method='linear'),0,-1)


def strata(validation_features, thresholds):
    require(thresholds.shape == (*validation_features.shape[1:],3) and
            np.isfinite(thresholds).all() and np.isfinite(validation_features).all(),
            'FROZEN_TRAIN_THRESHOLD_SHAPE_FINITE')
    require(np.all(np.diff(thresholds,axis=-1)>=0),'QUANTILE_MONOTONICITY')
    # Right insertion, including ties: degenerate quartiles can yield empty bins.
    return np.sum(validation_features[...,None]>=thresholds[None],axis=-1).astype(np.int8)


def shuffle_indices(count, seed=20261104):
    require(count>1,'SHUFFLE_NEEDS_MULTIPLE_ORIGINS')
    return np.random.Generator(np.random.PCG64(seed)).permutation(count)


def gate_arrays(weights):
    validate_weights(weights)
    w=np.asarray(weights,dtype=np.float64)
    log=np.zeros_like(w); np.log(w,out=log,where=w>0)
    entropy=-(w*log).sum(-1)/np.log(6)
    top=w.argmax(-1)
    ties=(w==w.max(-1,keepdims=True)).sum(-1)>1
    return entropy,top,ties


def loss_sums(prediction,target):
    require(prediction.shape==target.shape and prediction.ndim==3 and
            np.isfinite(prediction).all() and np.isfinite(target).all(),'LOSS_SHAPE_FINITE')
    error=np.asarray(prediction,dtype=np.float64)-np.asarray(target,dtype=np.float64)
    return np.square(error).sum(1),np.abs(error).sum(1)


def aggregate(sse,sae,horizon,mask=None):
    require(sse.shape==sae.shape and sse.ndim==2 and horizon>0 and
            np.isfinite(sse).all() and np.isfinite(sae).all() and
            np.all(sse>=0) and np.all(sae>=0),'LOSS_SUMS_CONTRACT')
    if mask is None:
        mask=np.ones(sse.shape,dtype=bool)
    require(mask.shape==sse.shape and mask.dtype==np.bool_,'STRATUM_MASK')
    count=int(mask.sum()); elements=count*horizon
    return dict(origin_channels=count,elements=elements,
                origins=int(np.count_nonzero(mask.any(1))),channels=int(np.count_nonzero(mask.any(0))),
                mse=float(sse[mask].sum()/elements) if elements else None,
                mae=float(sae[mask].sum()/elements) if elements else None)


def pairwise_seed_distance(means):
    require(set(means)=={42,123,999},'EXACT_THREE_SEEDS_REQUIRED')
    output=[]
    for a,b in ((42,123),(42,999),(123,999)):
        require(means[a].shape==means[b].shape and means[a].shape[-1]==6,'SEED_CHANNEL_MATCH')
        diff=np.abs(means[a]-means[b])
        output.append(dict(seed_a=a,seed_b=b,mean_channel_l1=float(diff.sum(-1).mean()),
                           max_channel_l1=float(diff.sum(-1).max())))
    return output
