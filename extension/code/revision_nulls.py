"""Independent FIGARCH/MS replication and missing-window/null checks."""
from revision_common import *
import time
import statsmodels.api as sm
from arch.univariate import FIGARCH
from arch.univariate import recursions
from numba import njit,prange
T=time.time()
def log(*x):print(round(time.time()-T,1),*x,flush=True)

@njit(parallel=True)
def figarch_paths(z,lam,intercept,initial,burn):
    B,N=z.shape;K=len(lam);out=np.empty((B,N-K-burn))
    for b in prange(B):
        sq=np.empty(N)
        for j in range(K):sq[j]=initial*z[b,j]*z[b,j]
        for t in range(K,N):
            v=intercept
            for j in range(K):v+=lam[j]*sq[t-j-1]
            x=z[b,t]*np.sqrt(v);sq[t]=x*x
            if t>=K+burn:out[b,t-K-burn]=x
    return out

def fsim(par,n,B,seed,K=1000,burn=2000):
    v=np.array([par['omega'],par['phi'],par['d'],par['beta']])
    lam=recursions.figarch_weights(v[1:],1,1,K)
    intercept=v[0]/(1-v[-1]);initial=intercept/(1-lam.sum())
    rng=np.random.default_rng(seed);nu=par['nu']
    z=rng.standard_t(nu,size=(B,K+burn+n))*np.sqrt((nu-2)/nu)
    y=figarch_paths(z,lam,intercept,initial,burn)
    # Verify against the package implementation using exactly the same errors.
    check,_=FIGARCH(1,1,truncation=K).simulate(v,n,lambda size:z[0].copy(),burn=burn)
    err=float(np.max(abs(check-y[0])));assert np.allclose(check,y[0],rtol=1e-11,atol=1e-10)
    y=y/100;y-=y.mean(1,keepdims=True)
    return y,dict(truncation=K,burn=burn,truncated_weight_sum=float(lam.sum()),
        initial_variance=float(initial),implementation_check_max_error=err)

def msim(par,n,B,seed,burn=2000):
    p00,p10=par[:2];mu=par[2:4];sigma=np.sqrt(par[4:6]);p0=p10/(1-p00+p10)
    rng=np.random.default_rng(seed);state=(rng.random(B)>=p0).astype(int);out=np.empty((B,n))
    for t in range(burn+n):
        state=(rng.random(B)>=np.where(state==0,p00,p10)).astype(int)
        x=mu[state]+sigma[state]*rng.normal(size=B)
        if t>=burn:out[:,t-burn]=x/100
    out-=out.mean(1,keepdims=True)
    return out

prices={'WTI':load('wti_daily_FRED_DCOILWTICO.csv'),'Brent':load('brent_daily_FRED_DCOILBRENTEU.csv')}
rows=[];fits=[]
for ai,(asset,price) in enumerate(prices.items()):
    for wi,(window,start,end) in enumerate([('2000-2026','2000-01-01',END),('2000-2019','2000-01-01','2019-12-31'),('Pre-2000','1986-01-01','1999-12-31')]):
        rr=np.log(price.where(price>0)).diff().dropna().loc[start:end]*100
        x=rr.clip(rr.quantile(.0005),rr.quantile(.9995));idx=x.index
        m=monthly_observed(price,start,end)
        trs=['raw','mar_jun'] if window=='2000-2026' else ['raw']
        with warnings.catch_warnings(record=True) as ww:
            fr=arch_model(x,mean='Constant',vol='FIGARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off')
        assert fr.convergence_flag==0
        fitrow=dict(asset=asset,window=window,model='FIGARCH-t',params=fr.params.to_dict(),converged=True,
             loglikelihood=float(fr.loglikelihood),warnings=[str(w.message) for w in ww])
        fits.append(fitrow)
        for K in ([1000,2000] if window=='2000-2026' else [1000]):
            ret,check=fsim(fr.params,len(idx),NREP,300001+10000*ai+100*wi+K,K)
            fitrow.setdefault('simulation_checks',[]).append(check)
            pp,dates=pp_index(ret,price,idx);own,_=agg(own_moves(ret),idx)
            for tr in trs:
                obs=float(band(mask(m.values,m.index,tr)))
                for construction,mm in [('price-weighted',pp),('own-price-path',own)]:
                    rows.append(dict(asset=asset,window=window,treatment=tr,model='FIGARCH-t',truncation=K,
                         construction=construction,S=obs,**mc(band(mask(mm,dates,tr)),obs)))
            log(asset,window,'FIGARCH',K,'complete')
        np.random.seed(3111+ai*100+wi)
        with warnings.catch_warnings(record=True) as ww:
            mf=sm.tsa.MarkovRegression(x.values,k_regimes=2,trend='c',switching_variance=True).fit(disp=False,search_reps=10)
        par=mf.params;assert mf.mle_retvals['converged']
        fits.append(dict(asset=asset,window=window,model='Gaussian Markov switching',params=dict(zip(mf.model.param_names,par)),
            converged=bool(mf.mle_retvals['converged']),loglikelihood=float(mf.llf),
            expected_duration_observations=[float(1/(1-par[0])),float(1/par[1])],
            stationary_probability_low_state=float(par[1]/(1-par[0]+par[1])),warnings=[str(w.message) for w in ww]))
        ret=msim(par,len(idx),NREP,32111+ai*100+wi);pp,dates=pp_index(ret,price,idx);own,_=agg(own_moves(ret),idx)
        for tr in trs:
            obs=float(band(mask(m.values,m.index,tr)))
            for construction,mm in [('price-weighted',pp),('own-price-path',own)]:
                rows.append(dict(asset=asset,window=window,treatment=tr,model='Gaussian Markov switching',truncation=None,
                    construction=construction,S=obs,**mc(band(mask(mm,dates,tr)),obs)))
        dump('persistent_nulls.json',rows);dump('persistent_null_parameters.json',fits)
        log(asset,window,'Markov complete')

# Missing windows, masked Brent and long blocks on the pre-COVID window.
wrows=[]
for ai,(asset,price) in enumerate(prices.items()):
    for wi,end in enumerate([END,'2019-12-31']):
        window='2000-2026' if wi==0 else '2000-2019';m=monthly_observed(price,end=end)
        trs=['raw','mar_jun'] if wi==0 else ['raw']
        for mi,model in enumerate(['GARCH','GJR','EGARCH']):
            fitr,idx,meta=fit_at(price,end=end,model=model)
            ret=simulate_returns(fitr.params,len(idx),NREP,410000+1000*ai+100*wi+mi,model)
            mm,dates=agg(own_moves(ret),idx)
            for tr in trs:
                obs=float(band(mask(m.values,m.index,tr)))
                wrows.append(dict(asset=asset,window=window,treatment=tr,model=model,construction='own-price-path',parameters=meta,
                    S=obs,**mc(band(mask(mm,dates,tr)),obs)))
        rr=np.log(price.where(price>0)).diff().dropna().loc['2000':end]
        for L in [252,504]:
            ix=stationary_indices(len(rr),NREP,L,np.random.default_rng(420001+1000*ai+100*wi+L))
            ret=rr.values[ix];ret-=ret.mean(1,keepdims=True);mm,dates=pp_index(ret,price,rr.index)
            for tr in trs:
                obs=float(band(mask(m.values,m.index,tr)))
                wrows.append(dict(asset=asset,window=window,treatment=tr,model=f'Block {L}',construction='price-weighted',
                    S=obs,**mc(band(mask(mm,dates,tr)),obs)))
        dump('window_nulls.json',wrows);log(asset,window,'short-memory and block checks complete')
pd.DataFrame([{k:v for k,v in r.items() if k not in ['parameters','mc_interval95']} for r in rows+wrows]).to_csv(OUT/'all_additional_nulls.csv',index=False)
log('All null checks complete')
