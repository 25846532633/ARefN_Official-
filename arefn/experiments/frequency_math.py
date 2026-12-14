"""Pure NumPy exact rFFT accounting; no dataset/model dependency."""
import numpy as np
BANDS=('DC','LOW','MID','HIGH')
def band_energy(x):
 x=np.asarray(x,dtype=np.float64)
 if x.ndim!=3 or not np.isfinite(x).all():raise ValueError('FINITE_B_TIME_C_REQUIRED')
 n=x.shape[1];f=np.fft.rfft(x,axis=1,norm='ortho');weights=np.full(f.shape[1],2.);weights[0]=1
 if n%2==0:weights[-1]=1
 e=abs(f)**2*weights[None,:,None]/n
 k=np.arange(f.shape[1],dtype=np.int64)
 # Exact integer comparisons for relative frequency 2*k/n. No floating boundary drift.
 masks=[k==0,(k>0)&(6*k<=n),(6*k>n)&(3*k<=n),3*k>n]
 out=np.stack([e[:,m].sum(1) for m in masks],-1)
 if not np.allclose(out.sum(-1),(x*x).mean(1),atol=1e-10,rtol=1e-10):raise ValueError('STOP_PARSEVAL_MISMATCH')
 return out

def correction(y,main,res):
 y,main,res=(np.asarray(x,dtype=np.float64) for x in (y,main,res))
 direct=((main-y)**2-(main+res-y)**2).mean(1)
 identity=(2*(y-main)*res-res**2).mean(1)
 spectral=(band_energy(main-y)-band_energy(main+res-y)).sum(-1)
 if not (np.allclose(direct,identity,atol=1e-10,rtol=1e-10) and np.allclose(direct,spectral,atol=1e-10,rtol=1e-10)):raise ValueError('STOP_CORRECTION_IDENTITY')
 return direct
