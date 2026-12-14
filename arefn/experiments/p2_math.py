"""Pure NumPy historical operators/statistics. No model, loader or checkpoint."""
import numpy as np

REFERENCES = ('NoShift', 'AllMean', 'Recent96', 'Recent48', 'Recent24', 'LastValue')
FEATURES = ('recent96_allmean_shift', 'historical_half_mean_shift',
            'historical_half_std_shift', 'local_global_scale_ratio')
SEEDS = (42, 123, 999)
CONDITIONS = ('Learned', 'TrainAverage', 'Uniform', 'Shuffled', 'StaticChannel')
PAIRS = tuple((i, j) for i in range(6) for j in range(i + 1, 6))
BANK_SCOPES = ('all_six_mean15', 'nonzero_five_mean10', 'noshift_anchor_mean5')
FLOOR = 1e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ma25(history):
    """Window-local replicate(12,12), 25 FP32 additions then divide by 25.

    No cumulative-sum subtraction: that would amplify FP32 cancellation.
    Native mathematical operator is pinned; bitwise Torch parity is not claimed.
    Real-data acceptance additionally requires P1 feature/stratum parity.
    """
    x = np.asarray(history)
    require(x.ndim == 3 and x.shape[1] == 336 and x.dtype == np.float32,
            'HISTORY_MUST_BE_FP32_B_336_C')
    require(np.isfinite(x).all(), 'NONFINITE_HISTORY')
    padded = np.pad(x, ((0, 0), (12, 12), (0, 0)), mode='edge')
    low = np.zeros_like(x)
    for k in range(25):
        np.add(low, padded[:, k:k + 336], out=low)
    np.divide(low, np.float32(25), out=low)
    return low


def centers(low):
    require(low.ndim == 3 and low.shape[1] == 336, 'LOW_SHAPE')
    out = np.empty((len(low), low.shape[2], 6), dtype=np.float32)
    out[..., 0] = 0
    for k, width in ((1, 336), (2, 96), (3, 48), (4, 24)):
        out[..., k] = low[:, -width:].mean(axis=1, dtype=np.float32)
    out[..., 5] = low[:, -1]
    require(np.isfinite(out).all(), 'NONFINITE_CENTERS')
    return out


def history_features(raw, low):
    raw = np.asarray(raw, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    scale_low = np.maximum(low.std(axis=1, ddof=0), FLOOR)
    scale_raw = np.maximum(raw.std(axis=1, ddof=0), FLOOR)
    return np.stack((abs(low[:, -96:].mean(1) - low.mean(1)) / scale_low,
                     abs(raw[:, 168:].mean(1) - raw[:, :168].mean(1)) / scale_raw,
                     abs(raw[:, 168:].std(1) - raw[:, :168].std(1)) / scale_raw,
                     low[:, -96:].std(1) / scale_low), axis=-1)


def assign_strata(features, thresholds):
    return (features[..., None] >= thresholds[None]).sum(-1).astype(np.int8)


def strata_reconstruction_diagnostic(cached, rebuilt, thresholds, authoritative):
    """Audit boundary flips without changing the frozen authoritative grouping."""
    require(cached.shape == rebuilt.shape == authoritative.shape and cached.ndim == 3,
            'STRATA_RECONSTRUCTION_SHAPE')
    require(np.isfinite(cached).all() and np.isfinite(rebuilt).all()
            and np.isfinite(thresholds).all(), 'STRATA_RECONSTRUCTION_NONFINITE')
    require(np.array_equal(assign_strata(cached, thresholds), authoritative),
            'P1_CACHED_STRATA_SELF_PARITY')
    error = abs(rebuilt - cached)
    tolerance = 1e-6 + 1e-6 * abs(cached)
    require(np.all(error <= tolerance), 'STOP_FEATURE_COORDINATE_PARITY')
    different = assign_strata(rebuilt, thresholds) != authoritative
    return dict(reconstructed_strata_exact=not bool(different.any()),
                mismatch_count=int(different.sum()),
                mismatch_count_per_feature=different.sum(axis=(0, 1)).tolist(),
                mismatch_count_per_channel_feature=different.sum(axis=0).tolist(),
                max_absolute_feature_error=error.max(axis=(0, 1)).tolist(),
                all_within_original_tolerance=True,
                original_tolerance='1e-6+1e-6*abs(cached)',
                authority='P1_CACHED_FEATURES_AND_FROZEN_THRESHOLDS')


def enforce_strata_policy(split, diagnostic):
    require(split in ('TRAIN', 'VALIDATION'), 'ONLY_TRAIN_VALIDATION_ALLOWED')
    require(diagnostic['all_within_original_tolerance'], 'STOP_FEATURE_COORDINATE_PARITY')
    # Train reuse is authoritative; its numeric/quantile guards remain mandatory.
    # Validation continues to require exact reconstruction of the sealed labels.
    if split == 'VALIDATION':
        require(diagnostic['reconstructed_strata_exact'],
                'STOP_RECONSTRUCTED_STRATA_MISMATCH:VALIDATION')


def validate_origins(actual, expected):
    require(actual.dtype == np.int64 and actual.ndim == 1, 'ORIGIN_DTYPE_SHAPE')
    require(np.array_equal(actual, np.asarray(expected, dtype=np.int64)),
            'ORIGIN_ORDER_OR_COVERAGE_MISMATCH')


def full_origin_range(source, horizon, split):
    require(split in ('TRAIN', 'VALIDATION'), 'ONLY_TRAIN_VALIDATION_ALLOWED')
    start = 336 if split == 'TRAIN' else source['train_end']
    stop = (source['train_end'] if split == 'TRAIN' else source['val_end']) - horizon + 1
    require(start < stop, 'NO_VALID_ORIGINS')
    return range(start, stop)


def origin_blocks(n, block_size):
    """Partition every row exactly once, in order; block size is not a sample cap."""
    require(isinstance(n, int) and n > 0 and isinstance(block_size, int) and block_size > 0,
            'INVALID_ORIGIN_BLOCK_GEOMETRY')
    for begin in range(0, n, block_size):
        yield slice(begin, min(begin + block_size, n))


def aligned_gate(weights, gate_origins, center_origins, channels):
    """Shapes alone cannot establish alignment: verify the sealed row identity."""
    validate_origins(gate_origins, center_origins)
    require(weights.shape == (len(center_origins), channels, 6), 'P1_GATE_ALIGNMENT')
    return weights


def adjacent_change(origins, combined):
    """Use only real consecutive IDs within one split, after all blocks are merged.

    Thus a consecutive pair across a compute-block boundary is retained, whereas
    a pair across an origin gap is excluded. No Train/Validation boundary pair.
    """
    require(origins.dtype == np.int64 and origins.ndim == 1 and len(origins) > 0,
            'ADJACENCY_ORIGIN_CONTRACT')
    require(combined.ndim == 2 and len(combined) == len(origins)
            and np.isfinite(combined).all(), 'ADJACENCY_VALUE_CONTRACT')
    steps = np.diff(origins)
    require(np.all(steps > 0), 'ADJACENCY_ORIGINS_NOT_STRICTLY_INCREASING')
    valid = steps == 1
    changes = abs(np.diff(combined, axis=0))[valid]
    return dict(adjacent_pairs=int(valid.sum()), excluded_gap_pairs=int((~valid).sum()),
                mean_absolute_change=changes.mean(0) if len(changes) else None)


def normalized_distances(mu, train_scale, history_scale):
    """Unordered absolute center distances; NoShift retained among all 15 pairs."""
    require(mu.ndim == 3 and mu.shape[-1] == 6, 'CENTER_SHAPE_N_C_6')
    require(np.all(mu[..., 0] == 0), 'NOSHIFT_NOT_ZERO')
    require(train_scale.shape == mu.shape[1:2] and history_scale.shape == mu.shape[:2],
            'DISTANCE_SCALE_SHAPE')
    d = np.stack([abs(mu[..., i].astype(np.float64) - mu[..., j]) for i, j in PAIRS], -1)
    require(np.isfinite(d).all(), 'DISTANCE_NONFINITE')
    return {'raw': d,
            'train_std': d / np.maximum(train_scale, FLOOR)[None, :, None],
            'history_low_std': d / np.maximum(history_scale, FLOOR)[..., None]}


def train_standardization(train_mu):
    """Per-channel five columns: fit only the fixed P1 Train origin set."""
    # Direct full-origin reductions per channel, not an approximate streamed SVD.
    mean = np.empty((train_mu.shape[1], 5), dtype=np.float64)
    std = np.empty_like(mean)
    for c in range(train_mu.shape[1]):
        five = np.asarray(train_mu[:, c, 1:], dtype=np.float64)
        mean[c], std[c] = five.mean(axis=0), five.std(axis=0, ddof=0)
    return mean, std


def fill_disagreement(mu, train_scale, history_scale, destination, block_size):
    """Exact per-row formulas, with bounded N_block*C*15 temporary arrays."""
    require(destination.shape == mu.shape[:2] + (2, 3), 'DISAGREEMENT_OUTPUT_SHAPE')
    for block in origin_blocks(len(mu), block_size):
        distances = normalized_distances(mu[block], train_scale, history_scale[block])
        destination[block] = np.stack([disagreement(distances[s])
                                     for s in ('train_std', 'history_low_std')], -2)


def pair_distance(mu, i, j, normalization, train_scale, history_scale):
    """One full N*C pair at a time; exact full-data quantiles remain available."""
    require((i, j) in PAIRS, 'INVALID_REFERENCE_PAIR')
    d = abs(mu[..., i].astype(np.float64) - mu[..., j])
    if normalization == 'train_std':
        d /= np.maximum(train_scale, FLOOR)[None, :]
    elif normalization == 'history_low_std':
        d /= np.maximum(history_scale, FLOOR)
    else:
        require(normalization == 'raw', 'UNKNOWN_DISTANCE_NORMALIZATION')
    require(np.isfinite(d).all(), 'DISTANCE_NONFINITE')
    return d


def disagreement(distance):
    """Separate zero-anchor displacement from spread among the other five centers."""
    nonzero = [k for k, (i, _) in enumerate(PAIRS) if i != 0]
    anchor = [k for k, (i, _) in enumerate(PAIRS) if i == 0]
    return np.stack((distance.mean(-1), distance[..., nonzero].mean(-1),
                     distance[..., anchor].mean(-1)), axis=-1)


def spectrum(five, train_mean, train_std):
    """Never refit on Validation, pool channels, or silently remove references."""
    five = np.asarray(five, dtype=np.float64)
    require(five.ndim == 2 and five.shape[1] == 5 and len(five) >= 5, 'SVD_MUST_HAVE_FIVE_COLUMNS')
    if not np.all(train_std > 0):
        return dict(status='NOT_AVAILABLE_TRAIN_CONSTANT_COLUMN', singular_values=None,
                    energy_fractions=None, effective_rank=None, numerical_rank=None), None
    z = (five - train_mean) / train_std
    require(np.isfinite(z).all(), 'SVD_NONFINITE')
    singular = np.linalg.svd(z, full_matrices=False, compute_uv=False)
    energy = singular ** 2
    if energy.sum() == 0:
        return dict(status='NOT_AVAILABLE_ZERO_ENERGY', singular_values=singular.tolist(),
                    energy_fractions=None, effective_rank=None, numerical_rank=0), z
    p = energy / energy.sum()
    positive = p[p > 0]
    effective_rank = float(np.exp(-(positive * np.log(positive)).sum()))
    tol = singular[0] * max(z.shape) * np.finfo(np.float64).eps
    return dict(status='PASS', singular_values=singular.tolist(), energy_fractions=p.tolist(),
                effective_rank=effective_rank, numerical_rank=int((singular > tol).sum())), z


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    require(x.shape == y.shape and x.ndim == 1 and np.isfinite(x).all()
            and np.isfinite(y).all(), 'CORRELATION_INPUT')
    if len(x) < 2:
        return None
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.clip(x @ y / denom, -1, 1)) if denom > 0 else None


def ranks(x):
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 1 and np.isfinite(x).all(), 'RANK_NONFINITE_OR_SHAPE')
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(count)
    return ((end - count + 1 + end) / 2.0)[inverse]


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def entropy(weights):
    w = np.asarray(weights, dtype=np.float64)
    require(w.ndim == 3 and w.shape[-1] == 6 and np.isfinite(w).all()
            and np.all((w >= 0) & (w <= 1)), 'GATE_WEIGHT_CONTRACT')
    require(np.allclose(w.sum(-1), 1, atol=2e-6, rtol=0), 'GATE_NOT_SIMPLEX')
    log = np.zeros_like(w)
    np.log(w, out=log, where=w > 0)
    return -(w * log).sum(-1) / np.log(6)


def describe(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    require(np.isfinite(x).all(), 'SUMMARY_NONFINITE')
    if not len(x):
        return dict(n=0, mean=None, sample_sd=None, minimum=None, q25=None,
                    median=None, q75=None, maximum=None, status='NOT_AVAILABLE_EMPTY')
    q = np.quantile(x, [0, .25, .5, .75, 1], method='linear')
    return dict(n=len(x), mean=float(x.mean()), sample_sd=float(x.std(ddof=1)) if len(x) > 1 else None,
                minimum=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]),
                maximum=float(q[4]), status='PASS')
