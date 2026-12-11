"""Shared numerical routines. All paths are relative to this file."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
from scipy import signal, stats
from arch import arch_model

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; OUT=ROOT/'results'; FIG=ROOT/'figures'
for d in (OUT,FIG): d.mkdir(exist_ok=True)
END='2026-09-29'
F=np.fft.rfftfreq(4096,1/12)[1:]
PER=1/F; DEN=(PER>=1)&(PER<=12); BAND=(PER>=3)&(PER<=4.5)
FAMILY=[(lo,lo+w) for w in (1.,1.5,2.) for lo in np.arange(1.5,10.01-w,.25)]
BM=np.array([((PER>=a)&(PER<=b)).astype(float) for a,b in FAMILY])

def load(name,end=END):
    d=pd.read_csv(DATA/name); d.columns=['date','value']
    d['date']=pd.to_datetime(d.date);d['value']=pd.to_numeric(d.value,errors='coerce')
    return d.dropna().set_index('date').value.sort_index().loc[:end]

def dump(name,obj):
    def default(x):
        if isinstance(x,(np.integer,np.floating)): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,(pd.Timestamp,Path)): return str(x)
        raise TypeError(type(x).__name__)
    (OUT/name).write_text(json.dumps(obj,indent=2,default=default,allow_nan=False))

def spec(x,standardize=True,taper='hann'):
    x=np.asarray(x,float); x=signal.detrend(x,axis=-1,type='linear')
    if standardize: x=x/x.std(axis=-1,keepdims=True)
    w=signal.get_window(taper,x.shape[-1])
    return abs(np.fft.rfft(x*w,n=4096,axis=-1)[...,1:])**2

def band(x):
    s=spec(x);return s[...,BAND].sum(-1)/s[...,DEN].sum(-1)

def bands(x):
    s=spec(x);return (s@BM.T)/s[...,DEN].sum(-1)[...,None]

def mc(sim,obs):
    n=len(sim);k=int(np.sum(np.asarray(sim)>=obs));p=(k+1)/(n+1)
    ci=stats.beta.ppf([.025,.975],[k+.5,k+.5],[n-k+.5,n-k+.5])
    return dict(p=p,exceedances=k,replicates=n,mc_se=float(np.sqrt(p*(1-p)/(n+1))),
                mc_interval95=ci.tolist(),null_q95=float(np.quantile(sim,.95)))

def agg(x,idx):
    """Calendar aggregation on precisely the supplied observation dates."""
    per=idx.to_period('M');codes,_=pd.factorize(per,sort=True)
    starts=np.r_[0,np.flatnonzero(np.diff(codes))+1];cnt=np.diff(np.r_[starts,len(idx)])
    return np.add.reduceat(x,starts,axis=-1)/cnt,per.unique().to_timestamp('M')

def mask(x,idx,treatment):
    y=np.array(x,copy=True)
    periods={'april':('2020-04','2020-04'),'mar_may':('2020-03','2020-05'),
             'mar_jun':('2020-03','2020-06'),'feb_jul':('2020-02','2020-07')}
    if treatment not in periods:return y
    a,b=periods[treatment];sel=(idx.to_period('M')>=a)&(idx.to_period('M')<=b)
    ix=np.flatnonzero(sel)
    if len(ix):
        l=ix[0]-1;r=ix[-1]+1
        assert l>=0 and r<len(idx)
        for k in ix:y[...,k]=y[...,l]+(y[...,r]-y[...,l])*(k-l)/(r-l)
    return y

def fit(price,start='2000-01-01',model='GARCH'):
    r=np.log(price.where(price>0)).diff().dropna().loc[start:END]*100
    r=r.clip(r.quantile(.0005),r.quantile(.9995))
    opts={'GARCH':dict(vol='GARCH',p=1,o=0,q=1),'GJR':dict(vol='GARCH',p=1,o=1,q=1),
          'EGARCH':dict(vol='EGARCH',p=1,o=1,q=1)}[model]
    with warnings.catch_warnings(record=True) as ww:
        res=arch_model(r,mean='Constant',dist='t',rescale=False,**opts).fit(disp='off')
    meta=dict(params=res.params.to_dict(),converged=res.convergence_flag==0,
              warnings=[str(w.message) for w in ww],loglikelihood=res.loglikelihood,aic=res.aic)
    if model!='EGARCH':
        persistence=res.params['alpha[1]']+res.params['beta[1]']+.5*res.params.get('gamma[1]',0)
        meta['persistence']=float(persistence)
    else:meta['persistence']=float(res.params['beta[1]'])
    return res,r.index,meta

def simulate_returns(params,n,B,seed,model='GARCH',burn=2000):
    """Vectorized independent paths, same recursions as arch; variance-unit t."""
    rng=np.random.default_rng(seed);nu=params['nu'];om=params['omega'];a=params['alpha[1]'];b=params['beta[1]']
    g=params.get('gamma[1]',0.);pers=a+b+g/2
    if model=='EGARCH':h=np.full(B,om/max(1-b,1e-6));zprev=np.zeros(B)
    else:
        if pers>=1:raise ValueError('Nonstationary variance null: '+str(pers))
        h=np.full(B,om/(1-pers));ep=np.zeros(B)
    out=np.empty((B,n))
    for j in range(burn+n):
        if model=='EGARCH':
            h=om+a*(abs(zprev)-np.sqrt(2/np.pi))+g*zprev+b*h
            scale=np.exp(.5*np.clip(h,-100,100))
        else:
            h=om+(a+g*(ep<0))*ep**2+b*h;scale=np.sqrt(h)
        z=rng.standard_t(nu,B)*np.sqrt((nu-2)/nu);e=scale*z
        if j>=burn:out[:,j-burn]=e/100
        if model=='EGARCH':zprev=z
        else:ep=e
    out-=out.mean(axis=1,keepdims=True)
    assert np.isfinite(out).all()
    return out

def own_moves(ret):
    cum=np.cumsum(ret,axis=1);shift=np.maximum(cum.max(axis=1),0)
    prices=np.exp(cum-shift[:,None]);prev=np.c_[np.exp(-shift),prices[:,:-1]]
    return abs(prices-prev)

def holm(p):
    p=np.asarray(p);o=np.argsort(p);r=np.empty_like(p)
    r[o]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[o]))
    return r

def stationary_indices(n,B,L,rng):
    ix=np.empty((B,n),int);ix[:,0]=rng.integers(n,size=B)
    for t in range(1,n):
        reset=rng.random(B)<1/L
        ix[:,t]=np.where(reset,rng.integers(n,size=B),(ix[:,t-1]+1)%n)
    return ix
