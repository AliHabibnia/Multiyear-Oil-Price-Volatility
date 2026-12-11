"""Pre-COVID search sensitivity and the missing masked-Brent monthly null.

Design fixed before this calculation: reuse the original 87 bands and five
start dates. COVID treatments are identical before 2020 and are not duplicated.
Independent calibration (999) and evaluation (1999) simulation banks.
"""
from revision_common import *

search=[]
for ai,(asset,fn) in enumerate([('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv')]):
    price=load(fn,end='2019-12-31')
    res,idx,meta=fit_at(price,start='1996-01-01',end='2019-12-31')
    ret=simulate_returns(res.params,len(idx),2998,650000+ai)
    mm,dates=agg(own_moves(ret),idx);obs=monthly_observed(price,start='1996-01-01',end='2019-12-31')
    sims=[];observed=[];labels=[]
    for start in [1996,1998,2000,2002,2004]:
        choose=dates.year>=start;od=obs[obs.index.year>=start]
        sims.append(bands(mm[:,choose]));observed.append(bands(od.values))
        labels.extend([(start,a,b) for a,b in FAMILY])
    ss=np.concatenate(sims,axis=1);oo=np.concatenate(observed)
    mean=ss[:999].mean(0);sd=ss[:999].std(0,ddof=1)
    zs=(ss[999:]-mean)/sd;zo=(oo-mean)/sd
    fixed=labels.index((2000,3.,4.5));bf=np.array([i for i,q in enumerate(labels) if q[0]==2000])
    search.append(dict(asset=asset,window='2000-2019',generator=meta,n_bands=87,n_specifications=len(labels),calibration_paths=999,evaluation_paths=1999,
        fixed=dict(S=float(oo[fixed]),**mc(ss[999:,fixed],oo[fixed])),
        original_band_adjusted=mc(zs[:,bf].max(1),zo[fixed]),
        original_full_adjusted=mc(zs.max(1),zo[fixed]),
        global_band=mc(zs[:,bf].max(1),zo[bf].max()),global_full=mc(zs.max(1),zo.max())))
dump('preCOVID_search.json',search)

price=load('brent_daily_FRED_DCOILBRENTEU.csv');m=monthly_observed(price);x=np.log(mask(m.values,m.index,'mar_jun'))
fits=[]
for p in range(1,13):
    X=np.column_stack([np.ones(len(x)-12)]+[x[12-j:len(x)-j] for j in range(1,p+1)])
    beta=np.linalg.lstsq(X,x[12:],rcond=None)[0];e=x[12:]-X@beta
    fits.append((len(e)*np.log(np.mean(e**2))+(p+1)*np.log(len(e)),p,beta,e))
bic,p,beta,e=min(fits,key=lambda z:z[0]);roots=np.roots(np.r_[1,-beta[1:]])
assert max(abs(roots))<1
rng=np.random.default_rng(660001);sim=np.full((NREP,1000+len(x)+p),x.mean());e=e-e.mean()
for j in range(p,sim.shape[1]):
    sim[:,j]=beta[0]+sum(beta[k]*sim[:,j-k] for k in range(1,p+1))+rng.choice(e,NREP)
so=float(band(np.exp(x)));sn=band(mask(np.exp(sim[:,-len(x):]),m.index,'mar_jun'))
dump('Brent_masked_monthly_sieve.json',dict(asset='Brent',treatment='mar_jun',order=p,params=beta.tolist(),
    roots_real=roots.real.tolist(),roots_imag=roots.imag.tolist(),S=so,**mc(sn,so)))
print('Pre-COVID search and masked-Brent monthly reference complete.')
