"""Component spectra, related-series windows, and natural-gas boundary audit."""
from revision_common import *
from numba import njit
import time
T=time.time()
def log(*x):print(round(time.time()-T,1),*x,flush=True)
rows=[]
for ai,(asset,fn) in enumerate([('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv')]):
    price=load(fn);res,idx,meta=fit(price);ret=simulate_returns(res.params,len(idx),NREP,610001+ai)
    cum=np.cumsum(ret,axis=1);shift=np.maximum(cum.max(1),0);pr=np.exp(cum-shift[:,None]);prev=np.c_[np.exp(-shift),pr[:,:-1]]
    a=abs(np.expm1(ret));PM,dates=agg(prev,idx);AM,_=agg(a,idx);M,_=agg(prev*a,idx)
    P=PM.mean(1,keepdims=True);A=AM.mean(1,keepdims=True);COV=M-PM*AM
    components=np.array([A*(PM-P),P*(AM-A),(PM-P)*(AM-A)+COV])
    dd=pd.DataFrame({'P':price.shift(),'a':abs(price/price.shift()-1)})
    dd=dd[(price>0)&(price.shift()>0)].dropna().loc['2000':]
    mo=dd.resample('ME').mean();moM=(dd.P*dd.a).resample('ME').mean();cv=moM-mo.P*mo.a
    p=mo.P.mean();aa=mo.a.mean();co=np.array([aa*(mo.P-p),p*(mo.a-aa),(mo.P-p)*(mo.a-aa)+cv])
    for tr in ['raw','mar_jun']:
        obs=mask(co,mo.index,tr);sim=mask(components,dates,tr)
        Z=np.fft.rfft(signal.detrend(obs,axis=1)*signal.get_window('hann',len(mo)),n=4096,axis=1)[:,1:]
        corr=float(np.real(np.sum(Z[0,BAND]*Z[1,BAND].conj()))/np.sqrt(np.sum(abs(Z[0,BAND])**2)*np.sum(abs(Z[1,BAND])**2)))
        for k,component in enumerate(['level','proportional','interaction']):
            so=float(band(obs[k]));rows.append(dict(asset=asset,treatment=tr,component=component,
                own_band_share=so,band_limited_level_proportional_correlation=corr,
                generator='Own-price-path GARCH-t with matching positive price pairs',**mc(band(sim[k]),so)))
    log(asset,'components complete')
for r,ph in zip(rows,holm([r['p'] for r in rows])):r['holm_12']=float(ph)
dump('component_spectral_checks.json',rows)

cross=[]
for ai,(asset,fn) in enumerate([('Heating oil','DHOILNYH.csv'),('Gasoline','DGASNYH.csv'),('Propane','DPROPANEMBTX.csv')]):
    price=load(fn)
    for wi,(start,end,label) in enumerate([('2000-01-01',END,'2000-2026'),('1986-01-01','1999-12-31','Pre-2000')]):
        if price.loc[start:end].empty:continue
        res,idx,meta=fit_at(price,start,end);m=monthly_observed(price,start,end)
        if meta['persistence']>=1:
            cross.append(dict(asset=asset,window=label,treatment='raw',parameters=meta,S=float(band(m.values)),p=None));continue
        ret=simulate_returns(res.params,len(idx),NREP,620001+100*ai+wi);mm,dates=agg(own_moves(ret),idx)
        for tr in (['raw','mar_jun'] if wi==0 else ['raw']):
            so=float(band(mask(m.values,m.index,tr)));cross.append(dict(asset=asset,window=label,treatment=tr,
               start=str(m.index[0].date()),n_months=len(m),parameters=meta,S=so,**mc(band(mask(mm,dates,tr)),so)))
        log(asset,label,'complete')
dump('cross_asset_windows.json',cross)

# Diagnose rather than force finite-variance stationarity in natural gas.
gas=load('DHHNGSP.csv',end='2026-09-30');fits=[];simrows=[]
for endpoint in [END,'2026-09-30']:
    for clipping in [0,.0005,.001]:
        for max_gap in [None,4]:
            rr=np.log(gas).diff();gaps=gas.index.to_series().diff().dt.days
            if max_gap is not None:rr=rr.where(gaps<=max_gap)
            rr=rr.dropna().loc['2000':endpoint]*100
            xx=rr.clip(rr.quantile(clipping),rr.quantile(1-clipping)) if clipping else rr
            with warnings.catch_warnings(record=True) as ww:
                res=arch_model(xx,mean='Constant',vol='GARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off')
            fits.append(dict(endpoint=endpoint,clipping=clipping,max_gap_days=max_gap,n_returns=len(xx),
                parameters=res.params.to_dict(),persistence=float(res.params['alpha[1]']+res.params['beta[1]']),
                converged=res.convergence_flag==0,warnings=[str(w.message) for w in ww]))
            if endpoint==END and clipping==.0005 and max_gap is None:primary=(res,xx)
res,xx=primary;p=res.params;idx=xx.index
@njit
def boundary_paths(z,omega,alpha,beta,initial,burn):
    B,N=z.shape;out=np.empty((B,N-burn));h=np.full(B,initial);eps=np.zeros(B)
    for t in range(N):
        h=omega+alpha*eps**2+beta*h;eps=z[:,t]*np.sqrt(h)
        if t>=burn:out[:,t-burn]=eps/100
    return out
m=monthly_observed(gas,end=END);calendar=m.index
for bi,burn in enumerate([500,2000]):
    for ji,(label,initial) in enumerate([('omega',p['omega']),('sample variance',xx.var(ddof=0))]):
        rng=np.random.default_rng(630001+100*bi+ji);nu=p['nu'];z=rng.standard_t(nu,size=(NREP,len(idx)+burn))*np.sqrt((nu-2)/nu)
        ret=boundary_paths(z,p['omega'],p['alpha[1]'],p['beta[1]'],initial,burn);ret-=ret.mean(1,keepdims=True)
        mm,dates=agg(own_moves(ret),idx)
        # Restore the entirely missing month instead of collapsing calendar time.
        full=np.empty((NREP,len(calendar)));loc=calendar.get_indexer(dates);full[:,loc]=mm
        for j in np.flatnonzero(~calendar.isin(dates)):full[:,j]=(full[:,j-1]+full[:,j+1])/2
        for tr in ['raw','mar_jun']:
            so=float(band(mask(m.values,calendar,tr)))
            simrows.append(dict(initialization=label,burn=burn,treatment=tr,S=so,
                label='Boundary GARCH finite-initialization sensitivity; no finite unconditional variance assumed',
                **mc(band(mask(full,calendar,tr)),so)))
dump('natural_gas_reconciliation.json',dict(fits=fits,boundary_simulations=simrows,
    prior_archive_persistence='1.0 in both masked and raw rows, rounded; prior raw input absent',
    conclusion='Earlier code allows an integrated-variance boundary and initializes at omega. The previous extension declined a finite-variance stationary null. Different policies, not demonstrated contradictory data.'))
log('Component and data audit complete')
