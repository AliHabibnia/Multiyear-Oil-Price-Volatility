"""Paired CPI-matching diagnostic for fixed 3–4.5-y band power in WTI and Brent."""
import argparse, hashlib, json, platform
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import scipy
from scipy import optimize, signal, special

def read(z, basename):
    name, = [n for n in z.namelist() if n.endswith('/data/'+basename+'.csv') and not n.startswith('__MACOSX/')]
    return pd.to_numeric(pd.read_csv(z.open(name),index_col=0,parse_dates=True).iloc[:,0],errors="coerce")

def mle(y):
    # Conditional Gaussian-scale recursion with standardized Student-t innovations.
    weights=.94**np.arange(75); weights/=weights.sum()
    bc=weights@((y-y.mean())[:75]**2)
    def nll(par):
        mu,omega,alpha,beta,nu=par
        if not(0<alpha and 0<beta and alpha+beta<1 and omega>0 and nu>2):return 1e12
        e=y-mu
        h=signal.lfilter([1],[1,-beta],omega+alpha*np.r_[bc,e[:-1]**2],zi=[beta*bc])[0]
        const=special.gammaln((nu+1)/2)-special.gammaln(nu/2)-.5*np.log(np.pi*(nu-2))
        return -len(y)*const+.5*np.log(h).sum()+((nu+1)/2)*np.log1p(e**2/(h*(nu-2))).sum()
    f=optimize.minimize(nll,[.03,.06,.09,.89,6],method='Nelder-Mead',
                        options={'maxiter':2600,'xatol':1e-9,'fatol':1e-7})
    if not f.success: raise ValueError(f.message)
    return f.x

def mask_interpolate(m, market):
    if market=='WTI':
        # 2020-02 and 2020-07 anchor four equally spaced monthly replacements.
        k=20*12+2
        for j in range(4): m[:,k+j]=m[:,k-1]+((j+1)/5)*(m[:,k+4]-m[:,k-1])
    return m

def shares(m):
    # Scale invariance of S permits skipping the division by the detrended-series SD.
    m=signal.detrend(m,axis=1)*signal.windows.hann(m.shape[1],sym=False)
    pw=np.abs(np.fft.rfft(m,4096,axis=1))**2; fr=np.fft.rfftfreq(4096,1/12)
    return pw[:,(fr>=1/4.5)&(fr<=1/3)].sum(1)/pw[:,(fr>=1/12)&(fr<=1)].sum(1)

def run(price,cpi,market,seed,N,bs=100):
    price=price.dropna().loc[:'2026-09-30']; real_factor=cpi.iloc[-1]/cpi.reindex(price.index,method='ffill').ffill()
    # Observed differences formed before slicing the sample, just as in the v1 archive.
    y0=price.diff().abs().loc['2000':]
    y1=(price*real_factor).diff().abs().loc['2000':]
    obs=pd.concat([y0,y1],axis=1).resample('MS').mean()
    Snom,Sreal=shares(mask_interpolate(obs.to_numpy(copy=True).T,market))
    r=100*np.log(price.where(price>0)).diff().dropna().loc['2000':]
    clip=r.quantile([.0005,.9995]);y=r.clip(*clip).to_numpy()
    mu,om,a,b,nu=mle(y); idx=r.index
    # The simulated grid uses only v1's positive-pair return dates. Both removed WTI dates
    # fall in April 2020; WTI's focal specification replaces this whole monthly value.
    preceding=price.index[price.index.get_loc(idx[0])-1]
    D=real_factor.reindex(pd.DatetimeIndex([preceding]).append(idx)).to_numpy()
    assert np.isfinite(D).all() and len(D)==1+len(idx)
    months=idx.to_period('M').asi8; first=np.r_[0,np.flatnonzero(np.diff(months))+1]
    num=np.diff(np.r_[first,len(idx)]); assert len(num)==len(obs)==321
    rng=np.random.default_rng(seed); nulln=[];nullr=[]
    for jj in range(0,N,bs):
        nB=min(bs,N-jj); ns=len(idx); z=rng.standard_t(nu,(ns+500,nB))*np.sqrt((nu-2)/nu)
        h=np.full(nB,om/(1-a-b));e=np.empty((nB,ns))
        for i,zt in enumerate(z):
            shock=np.sqrt(h)*zt;h=om+a*shock**2+b*h
            if i>=500:e[:,i-500]=shock
        e=(e-e.mean(1)[:,None])/100 # retain v1's path-specific centering
        logp=np.column_stack((np.zeros(nB),np.cumsum(e,axis=1)))
        # A constant price multiplier per path cancels in the dimensionless S ratio.
        p=np.exp(logp-logp.max(1)[:,None])
        for path,store in ((p,nulln),(p*D,nullr)):
            dx=np.abs(np.diff(path,axis=1)); mon=np.add.reduceat(dx,first,axis=1)/num
            store.extend(shares(mask_interpolate(mon,market)))
    nulln=np.array(nulln);nullr=np.array(nullr)
    def summ(s,th):
        k=int(np.count_nonzero(s>=th));p=(k+1)/(len(s)+1)
        return dict(S_observed=float(th),n=int(len(s)),exceedances=k,p=p,mcse=float(np.sqrt(p*(1-p)/len(s))),null_q95=float(np.quantile(s,.95)))
    diff=1.0*(nullr>=Sreal)-1.0*(nulln>=Sreal)
    print(market, 'nominal',summ(nulln,Snom), 'nominal null vs real observation',summ(nulln,Sreal),'matched CPI',summ(nullr,Sreal),flush=True)
    return dict(market=market,seed=seed,fitted_mu_pct=mu,omega=om,alpha=a,beta=b,nu=nu,
                observed_daily_differences=int(y0.notna().sum()),observed_real_differences=int(y1.notna().sum()),fitted_daily_returns=len(r),
                observed_months=len(obs),initial_deflator_lag=preceding.date().isoformat(),first=idx[0].date().isoformat(),last=idx[-1].date().isoformat(),
                clipping_quantiles_pct=clip.tolist(),interpolated=market=='WTI',cpi_final_month=cpi.index[-1].date().isoformat(),
                nominal=summ(nulln,Snom),nominal_null_real_observation=summ(nulln,Sreal),matched_CPI=summ(nullr,Sreal),
                paired_p_difference_at_real_obs=float(diff.sum()/(N+1)),paired_mcse_at_real_obs=float(diff.std(ddof=1)/np.sqrt(N)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path);parser.add_argument('--paths',type=int,default=9999)
    parser.add_argument('--output',type=Path,default=Path('cpi_matched_results.json')); args=parser.parse_args()
    if args.paths<2:parser.error('--paths must be at least 2')
    with ZipFile(args.archive) as z:
        cpi=read(z,'cpi_monthly_FRED_CPIAUCSL')
        rows=[run(read(z,name),cpi,m,sd,args.paths) for name,m,sd in
              [('wti_daily_FRED_DCOILWTICO','WTI',2026120101),('brent_daily_FRED_DCOILBRENTEU','Brent',2026120102)]]
    ds=dict(input_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,
            pandas=pd.__version__,scipy=scipy.__version__,rows=rows)
    args.output.write_text(json.dumps(ds,indent=2)+'\n')
if __name__=='__main__': main()
