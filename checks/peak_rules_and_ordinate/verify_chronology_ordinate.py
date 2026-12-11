"""Recompute WTI chronology and largest spectral ordinate; see README for invocation."""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy import signal, optimize, special

def member(z, suffix):
    return z.open(next(n for n in z.namelist() if n.endswith(suffix) and '__MACOSX' not in n))

def fit_standard_t(ret):
    # Fit on daily log returns in percent, clipped at the two paper quantiles.
    y = ret.clip(*ret.quantile([.0005, .9995])).to_numpy()
    w = .94 ** np.arange(75); w /= w.sum()
    backcast = w @ ((y-y.mean())[:75]**2)
    def nll(par):
        mu, om, a, b, nu = par
        if not (0<a and 0<b and a+b<1 and om>0 and nu>2): return 1e12
        e = y-mu
        v = signal.lfilter([1], [1,-b], om+a*np.r_[backcast,e[:-1]**2], zi=[b*backcast])[0]
        c = special.gammaln((nu+1)/2)-special.gammaln(nu/2)-.5*np.log(np.pi*(nu-2))
        return -len(v)*c + .5*np.log(v).sum() + .5*(nu+1)*np.log1p(e**2/(v*(nu-2))).sum()
    res = optimize.minimize(nll, [.03,.06,.09,.89,6.], method='Nelder-Mead',
        options={'maxiter':2200,'xatol':1e-9,'fatol':1e-7})
    if not res.success: raise RuntimeError(res.message)
    return res.x

with ZipFile(sys.argv[1]) as z:
    price = pd.read_csv(member(z, '/wti_daily_FRED_DCOILWTICO.csv'), index_col=0, parse_dates=True).iloc[:,0]
    ref = pd.read_csv(member(z,'/null_band_shares.csv'))['2000-2026_masked_garch'].to_numpy()
price = pd.to_numeric(price, errors='coerce').dropna().loc[:'2026-09-30']
idx = price.diff().abs().resample('MS').mean()
idx.loc['2020-03':'2020-06'] = np.nan
idx = idx.interpolate()
for distance in (18,24,30):
    sm=idx.rolling(6, center=True, min_periods=3).mean()
    loc=signal.find_peaks(sm, distance=distance, prominence=.5*sm.std())[0]
    dates=sm.index[loc]; dates=dates[dates.year>=2000]
    yrs=dates.year + (dates.month-.5)/12; slope,intercept=np.polyfit(np.arange(len(dates)),yrs,1)
    print(f'gap >= {distance} months: n={len(dates)}; next={slope*len(dates)+intercept:.5f}; slope={slope:.5f}; dates=',','.join(dates.strftime('%Y-%m')))
ret=100*np.log(price.where(price>0)).diff().dropna().loc['2000-01':]
mu,om,a,b,nu=fit_standard_t(ret)
print(f'fitted return model: mu={mu:.7f}, omega={om:.7f}, alpha={a:.7f}, beta={b:.7f}, nu={nu:.7f}')
months=12*(ret.index.year-2000)+ret.index.month-1
starts=np.r_[0,np.flatnonzero(np.diff(months))+1]; counts=np.diff(np.r_[starts,len(months)])
f=np.arange(2049)*12/4096; domain=(f>=1/12)&(f<=1); band=(f>=1/4.5)&(f<=1/3)
def stats(x):
    y=signal.detrend(x,axis=-1)*signal.windows.hann(x.shape[-1],sym=False)
    P=np.abs(np.fft.rfft(y,4096,axis=-1))**2; d=P[...,domain].sum(axis=-1)
    return P[...,band].sum(axis=-1)/d, P[...,domain].max(axis=-1)/d
sobs,gobs=stats(idx.loc['2000-01':].to_numpy())
print(f'observed S={sobs:.9f}, largest ordinate share g={gobs:.9f}')
# Generate the random numbers path-major to mimic the v1 path-by-path loop. 500
# observations are discarded in each of mean/volatility sim (1,000 in total).
seed=20261; rng=np.random.default_rng(seed); n=len(ret); B=100; bank=[]; ords=[]
for i in range(10):
    z=rng.standard_t(nu,(B,n+1000))*np.sqrt((nu-2)/nu)
    e=np.empty((B,n)); v=np.full(B,om/(1-a-b))
    for t in range(n+1000):
        et=np.sqrt(v)*z[:,t]
        v=om+a*et**2+b*v
        if t>=1000: e[:,t-1000]=et
    r=e/100; r-=r.mean(axis=1,keepdims=True)
    cum=r.cumsum(axis=1); mx=cum.max(axis=1)
    level=np.exp(cum-mx[:,None]); delta=np.abs(np.diff(np.c_[np.exp(-mx),level],axis=1))
    m=np.add.reduceat(delta, starts, axis=1)/counts
    march=(2020-2000)*12+2
    for j in range(4):
        w=(j+1)/5; m[:,march+j]=(1-w)*m[:,march-1]+w*m[:,march+4]
    s,g=stats(m); bank.extend(s); ords.extend(g)
bank=np.asarray(bank); ords=np.asarray(ords)
print(f'seed={seed}, B_total={len(ords)}, g exceedances={(ords>=gobs).sum()}, g p={((ords>=gobs).sum()+1)/(len(ords)+1):.6f}, S p={((bank>=sobs).sum()+1)/(len(ords)+1):.6f}')
print('first 5 S, reproduced',np.round(bank[:5],6),'archived',np.round(ref[:5],6))
print(f'archive bank concordance, correlation={np.corrcoef(bank,ref)[0,1]:.6f}; median absolute difference={np.median(np.abs(bank-ref)):.7f}; max difference={np.abs(bank-ref).max():.7f}')
