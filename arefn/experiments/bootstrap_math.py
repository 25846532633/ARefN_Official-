"""Two numerical kernels copied from the original S10 temporal.py."""
import numpy as np

def bootstrap(x,length,seed):
    """Standard moving blocks. Center the null at the resampling expectation."""
    n=len(x); rng=np.random.default_rng(seed); whole,tail=divmod(n,length)
    cs=np.r_[0.,np.cumsum(x,dtype=np.float64)]
    blocks=cs[length:]-cs[:-length]
    draws=rng.integers(0,len(blocks),(2000,whole+bool(tail)))
    sums=blocks[draws[:,:whole]].sum(1)
    if tail:
        st=draws[:,-1];sums+=cs[st+tail]-cs[st]
    draws_mean=sums/n
    tail_mean=np.mean(cs[tail:tail+len(blocks)]-cs[:len(blocks)]) if tail else 0.
    expectation=(whole*blocks.mean()+tail_mean)/n
    centered=draws_mean-expectation
    p=(1+np.count_nonzero(abs(centered)>=abs(x.mean())))/2001
    ci=np.quantile(draws_mean,[.025,.975])
    return float(p),ci.tolist(),float(np.std(draws_mean,ddof=1))

def holm(p):
    p=np.asarray(p); order=np.argsort(p,kind='stable')
    q=np.empty_like(p);q[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return q
