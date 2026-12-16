"""Independent small-window reference implementations for EPS integration.
Not upstream source; use upstream implementations where available. SI unless noted.
No GUI, no network, no model dependencies. Never run these whole-array routines on 100 GB.
"""
from dataclasses import dataclass
import numpy as np
from scipy import signal, optimize, special, sparse
from scipy.sparse.linalg import lsqr

def finite_runs(x):
    x=np.asarray(x); d=np.diff(np.r_[False,np.isfinite(x),False].astype(np.int8))
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

@dataclass
class RecursiveSTA:
    """Gap-reset, chunk-continuous recursion. Global sample index is Python int."""
    nsta:int; nlta:int; warmup:int|None=None
    sta:float=0.; lta:float=0.; run_n:int=0; index:int=0
    def __post_init__(self):
        if not 0<self.nsta<self.nlta: raise ValueError('0 < nsta < nlta required')
        if self.warmup is None: self.warmup=2*self.nlta
        if self.warmup<self.nlta: raise ValueError('warmup >= nlta required')
    def feed(self,x):
        out=np.full(len(x),np.nan)
        for i,v in enumerate(x):
            self.index+=1
            if not np.isfinite(v): self.sta=self.lta=0.; self.run_n=0; continue
            e=float(v)**2
            self.sta+=(e-self.sta)/self.nsta; self.lta+=(e-self.lta)/self.nlta
            self.run_n+=1
            if self.run_n>=self.warmup and self.lta>0: out[i]=self.sta/self.lta
        return out

def aic_pick(x, min_samples=10):
    """Local two-variance change point; returns split index, curve. Not a phase classifier."""
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all() or len(x)<2*min_samples or np.var(x)==0: raise ValueError('finite nonconstant search window required')
    x=x-x.mean(); n=len(x); s=np.r_[0.,np.cumsum(x)]; q=np.r_[0.,np.cumsum(x*x)]; k=np.arange(min_samples,n-min_samples+1)
    v1=q[k]/k-(s[k]/k)**2; v2=(q[n]-q[k])/(n-k)-((s[n]-s[k])/(n-k))**2
    floor=np.finfo(float).eps*np.var(x); a=np.full(n+1,np.nan)
    a[k]=k*np.log(np.maximum(v1,floor))+(n-k)*np.log(np.maximum(v2,floor))
    return int(np.nanargmin(a)),a

def normalized_template(x,t):
    """Pearson coefficient per fully valid window; index is template start, not midpoint."""
    x=np.asarray(x,float); t=np.asarray(t,float); m=len(t)
    if m<2 or len(x)<m or not np.isfinite(t).all(): raise ValueError('invalid template')
    t=t-t.mean(); tn=np.linalg.norm(t)
    if tn==0: raise ValueError('constant template')
    valid=np.isfinite(x); z=np.where(valid,x,0.); z=z-(z[valid].mean() if valid.any() else 0.)
    def sums(a):
        c=np.r_[0.,np.cumsum(a,dtype=float)]; return c[m:]-c[:-m]
    v=sums(z*z)-sums(z)**2/m
    ok=(sums(valid)==m)&(v>np.finfo(float).eps*np.maximum(sums(z*z),1e-300))
    r=np.full(len(x)-m+1,np.nan); num=signal.correlate(z,t,mode='valid',method='fft')
    r[ok]=np.clip(num[ok]/(tn*np.sqrt(v[ok])),-1,1)
    return r

def local_location(stations_xyz, arrival_s, speed_m_s, sigma_s, x0, bounds):
    """Simplified homogeneous 3D location. z convention chosen by caller; all xyz in m.
    travel-time model does NOT handle layered/refraction. Refuses rank-deficient geometry.
    """
    a=np.asarray(stations_xyz,float); t=np.asarray(arrival_s,float); v=np.broadcast_to(np.asarray(speed_m_s,float),t.shape); s=np.broadcast_to(np.asarray(sigma_s,float),t.shape)
    if a.shape!=(len(t),3) or len(t)<5 or len(np.unique(a,axis=0))<4 or np.any(v<=0) or np.any(s<=0): raise ValueError('insufficient geometry or invalid velocity/errors')
    if not all(np.isfinite(y).all() for y in [a,t,v,s]):raise ValueError('nonfinite input')
    def residual(p):return (p[3]+np.linalg.norm(a-p[:3],axis=1)/v-t)/s
    fit=optimize.least_squares(residual,x0,bounds=bounds,x_scale='jac')
    if not fit.success or np.linalg.matrix_rank(fit.jac)<4:raise ValueError('location not resolved')
    res=residual(fit.x)*s; dof=len(t)-4
    cov=np.linalg.pinv(fit.jac.T@fit.jac)*np.sum(fit.fun**2)/dof
    return {'origin':fit.x,'residual_s':res,'rms_s':np.sqrt(np.mean(res**2)),'covariance':cov,'condition':np.linalg.cond(fit.jac),'method':'homogeneous weighted least squares (local model only)'}

def brune_fit(f,amp,sigma):
    """Displacement spectral plateau and corner only, NOT M0 without path corrections."""
    f=np.asarray(f,float); a=np.asarray(amp,float); s=np.broadcast_to(np.asarray(sigma,float),a.shape)
    if len(f)<6 or np.any(f<=0) or np.any(a<=0) or np.any(s<=0) or not all(np.isfinite(z).all() for z in [f,a,s]):raise ValueError('positive finite data and errors required')
    def pred(p):return np.exp(p[0])/(1+(f/np.exp(p[1]))**2)
    fit=optimize.least_squares(lambda p:(pred(p)-a)/s,[np.log(a.max()),np.log(np.median(f))],bounds=([-np.inf,np.log(f.min())],[np.inf,np.log(f.max())]))
    plateau,fc=np.exp(fit.x)
    return dict(plateau=plateau,corner_hz=fc,predicted=pred(fit.x),residual=pred(fit.x)-a,success=bool(fit.success),edge_limited=bool(fc<=1.05*f.min() or fc>=f.max()/1.05))

def hvsr_stats(z,n,e):
    """Already processed amplitude spectra [window, frequency]. Invalid bins remain NaN."""
    z,n,e=map(lambda x:np.asarray(x,float),(z,n,e))
    if z.shape!=n.shape or z.shape!=e.shape or z.ndim!=2:raise ValueError('aligned 2D spectra required')
    h=np.hypot(n,e)/np.sqrt(2); ok=np.isfinite(h)&np.isfinite(z)&(h>0)&(z>0)&(n>=0)&(e>=0)
    l=np.full(z.shape,np.nan); l[ok]=np.log(h[ok])-np.log(z[ok]); count=np.sum(ok,axis=0)
    avg=np.divide(np.nansum(l,axis=0),count,out=np.full(count.shape,np.nan,dtype=float),where=count>0)
    ss=np.nansum((l-avg)**2,axis=0); var=np.divide(ss,count-1,out=np.full(count.shape,np.nan,dtype=float),where=count>1)
    with np.errstate(over='ignore'):
        g=np.exp(avg); sig=np.exp(np.sqrt(var))
    g[~np.isfinite(g)]=np.nan; sig[~np.isfinite(sig)]=np.nan
    return dict(mean=g,sigma_factor=sig,n=count,lower=g/sig,upper=g*sig)

def spac_candidates(freq_hz,dist_m,rho,velocity_grid_m_s):
    """Single-frequency weighted Bessel misfit grid. Returns ALL misfits, not a unique mode."""
    r=np.asarray(dist_m,float); y=np.asarray(rho,float); c=np.asarray(velocity_grid_m_s,float)
    if freq_hz<=0 or r.shape!=y.shape or len(r)<2 or np.any(r<=0) or np.any(c<=0) or not all(np.isfinite(v).all() for v in [r,y,c]):raise ValueError('invalid SPAC observations')
    pred=special.j0(2*np.pi*freq_hz*r[:,None]/c[None,:]); mis=np.mean((pred-y[:,None])**2,axis=0)
    return c,mis

def noise_correlation(a,b,fs,maxlag_s):
    """C_AB lag convention: positive lag means B arrives later than A. Finite common window."""
    a=np.asarray(a,float); b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2 or fs<=0 or maxlag_s<0 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('finite aligned window required')
    a=a-a.mean(); b=b-b.mean(); norm=np.linalg.norm(a)*np.linalg.norm(b)
    if norm==0:raise ValueError('constant input')
    lag=signal.correlation_lags(len(b),len(a)); cc=signal.correlate(b,a,method='fft')/norm; keep=np.abs(lag)<=maxlag_s*fs
    return lag[keep]/fs,cc[keep]

def phase_weighted_stack(traces,power=2):
    a=np.asarray(traces,float)
    if a.ndim!=2 or not np.isfinite(a).all() or not len(a):raise ValueError('finite aligned traces required')
    z=signal.hilbert(a,axis=1); amp=np.abs(z); p=np.divide(z,amp,out=np.zeros_like(z),where=amp>0)
    return a.mean(axis=0)*np.abs(p.mean(axis=0))**power

def ground_motion(acc_m_s2,fs):
    """Arias intensity and significant duration from response/baseline-corrected acceleration."""
    from scipy.integrate import cumulative_trapezoid
    a=np.asarray(acc_m_s2,float)
    if a.ndim!=1 or len(a)<2 or fs<=0 or not np.isfinite(a).all():raise ValueError('finite acceleration required')
    t=np.arange(len(a))/fs; ai=np.pi/(2*9.80665)*cumulative_trapezoid(a*a,t,initial=0)
    if ai[-1]<=0:raise ValueError('zero energy')
    return dict(pga_m_s2=float(np.max(np.abs(a))),arias_m_s=float(ai[-1]),d5_95_s=float(np.interp(.95*ai[-1],ai,t)-np.interp(.05*ai[-1],ai,t)),time_s=t,cumulative_arias=ai)

def invert_slowness(G,t,sigma,damping,reference):
    """Small straight-ray linear inversion; caller constructs G [m], t [s], model [s/m]."""
    G=sparse.csr_matrix(G); t=np.asarray(t,float); s=np.broadcast_to(np.asarray(sigma,float),t.shape); m0=np.asarray(reference,float)
    if G.shape!=(len(t),len(m0)) or np.any(s<=0) or damping<=0:raise ValueError('invalid inverse problem')
    W=sparse.diags(1/s); A=sparse.vstack((W@G,damping*sparse.eye(G.shape[1]))); b=np.r_[t/s,damping*m0]
    r=lsqr(A,b); m=r[0]; return dict(slowness=m,positive=bool((m>0).all()),residual_s=G@m-t,istop=r[1],iterations=r[2])
