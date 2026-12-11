"""Run the complete spectral, selection, decomposition and chronology extension."""
from common import *
import time
from scipy.signal import find_peaks
T=time.time()
def log(*x):print(round(time.time()-T,1),*x,flush=True)
WTI=load('wti_daily_FRED_DCOILWTICO.csv');BRENT=load('brent_daily_FRED_DCOILBRENTEU.csv')
B=1999;ROWS=[];PARAMS={}

for ai,(asset,price) in enumerate([('WTI',WTI),('Brent',BRENT)]):
    raw=price.diff().abs().dropna().loc['2000':];obs=raw.resample('ME').mean()
    for mi,model in enumerate(['GARCH','GJR','EGARCH']):
        res,idx,meta=fit(price,model=model);PARAMS[asset+'_'+model]=meta
        ret=simulate_returns(res.params,len(idx),B,15000+ai*100+mi,model)
        daily=own_moves(ret);mm,dates=agg(daily,idx)
        treatments=['raw','april','mar_may','mar_jun','feb_jul','winsor'] if asset=='WTI' else ['raw']
        for tr in treatments:
            if tr=='winsor':
                sm,_=agg(np.minimum(daily,np.quantile(daily,.995,axis=1)[:,None]),idx)
                om=raw.clip(upper=raw.quantile(.995)).resample('ME').mean().values
            else:sm=mask(mm,dates,tr);om=mask(obs.values,obs.index,tr)
            so=float(band(om));sn=band(sm)
            ROWS.append(dict(asset=asset,model=model,treatment=tr,S=so,**mc(sn,so)))
        # Paired support without the two undefined log-return transitions.
        if asset=='WTI' and model=='GARCH':
            matched=raw.reindex(idx).resample('ME').mean();so=float(band(matched.values))
            ROWS.append(dict(asset=asset,model=model,treatment='positive_pairs_only',S=so,**mc(band(mm),so)))
        if model=='GARCH':
            np.savez_compressed(OUT/f'{asset}_garch_nulls.npz',raw=band(mm),
                                masked=band(mask(mm,dates,'mar_jun')))
        log(asset,model,'complete')
dump('null_models.json',dict(rows=ROWS,parameters=PARAMS))
pd.DataFrame(ROWS).drop(columns='mc_interval95').to_csv(OUT/'null_models.csv',index=False)

# Selection-aware simulation with independent calibration and evaluation banks.
log('joint search')
res,idx,meta=fit(WTI,start='1996-01-01');Bcal=999;Beval=1999
ret=simulate_returns(res.params,len(idx),Bcal+Beval,23071)
mm,dates=agg(own_moves(ret),idx)
obs=WTI.diff().abs().dropna().loc['1996':].resample('ME').mean()
all_s=[];all_o=[];labels=[]
for start in [1996,1998,2000,2002,2004]:
    choose=dates.year>=start;od=obs[obs.index.year>=start]
    for tr in ['raw','april','mar_may','mar_jun','feb_jul']:
        ss=bands(mask(mm[:,choose],dates[choose],tr));oo=bands(mask(od.values,od.index,tr))
        all_s.append(ss);all_o.append(oo)
        labels.extend([(start,tr,a,b) for a,b in FAMILY])
ss=np.concatenate(all_s,axis=1);oo=np.concatenate(all_o)
mean=ss[:Bcal].mean(0);sd=ss[:Bcal].std(0,ddof=1)
zs=(ss[Bcal:]-mean)/sd;zo=(oo-mean)/sd
fixed=labels.index((2000,'mar_jun',3.,4.5))
bandfam=np.array([i for i,q in enumerate(labels) if q[:2]==(2000,'mar_jun')])
results={'generator':meta,'n_bands':len(FAMILY),'n_specs':len(labels),'calibration':Bcal,'evaluation':Beval,
 'fixed':dict(S=float(oo[fixed]),**mc(ss[Bcal:,fixed],oo[fixed])),
 'band_search':dict(statistic=float(zo[bandfam].max()),**mc(zs[:,bandfam].max(1),zo[bandfam].max())),
 'full_search':dict(statistic=float(zo.max()),**mc(zs.max(1),zo.max())),
 'baseline_adjusted_full':dict(statistic=float(zo[fixed]),**mc(zs.max(1),zo[fixed])),
 'best_specification':labels[int(zo.argmax())]}
dump('search_adjustment.json',results)
pd.DataFrame(labels,columns=['start','treatment','band_lo','band_hi']).assign(S=oo,z=zo).to_csv(OUT/'search_specifications.csv',index=False)
np.savez_compressed(OUT/'search_null_statistics.npz',fixed=ss[Bcal:,fixed],max_band=zs[:,bandfam].max(1),max_all=zs.max(1))
del ret,ss,zs,all_s
log('selection',results['fixed']['p'],results['band_search']['p'],results['full_search']['p'])

# Monthly log-index AR sieve, with BIC selection and residual resampling.
sieve=[]
for ai,(asset,price,tr) in enumerate([('WTI',WTI,'mar_jun'),('WTI',WTI,'raw'),('Brent',BRENT,'raw')]):
    m=price.diff().abs().dropna().loc['2000':].resample('ME').mean()
    x=np.log(mask(m.values,m.index,tr));fits=[]
    # Same sample for lag-order selection.
    for p in range(1,13):
        X=np.column_stack([np.ones(len(x)-12)]+[x[12-j:len(x)-j] for j in range(1,p+1)])
        beta=np.linalg.lstsq(X,x[12:],rcond=None)[0];e=x[12:]-X@beta
        bic=len(e)*np.log(np.mean(e**2))+(p+1)*np.log(len(e));fits.append((bic,p,beta,e))
    bic,p,beta,e=min(fits,key=lambda z:z[0]);roots=np.roots(np.r_[1,-beta[1:]])
    if np.max(abs(roots))>=1:raise ValueError('Unstable sieve selected')
    rng=np.random.default_rng(3301+ai);sim=np.full((B,1000+len(x)+p),x.mean());e=e-e.mean()
    for j in range(p,sim.shape[1]):
        sim[:,j]=beta[0]+sum(beta[k]*sim[:,j-k] for k in range(1,p+1))+rng.choice(e,B)
    simulated=mask(np.exp(sim[:,-len(x):]),m.index,tr);so=float(band(np.exp(x)));sn=band(simulated)
    sieve.append(dict(asset=asset,treatment=tr,order=p,max_root=float(max(abs(roots))),params=beta.tolist(),S=so,**mc(sn,so)))
dump('monthly_sieve.json',sieve);log('sieve complete')

# Exact identity and cross-spectral attribution. Only positive price pairs.
decomp=[]
for asset,price,tr in [('WTI',WTI,'mar_jun'),('WTI',WTI,'raw'),('Brent',BRENT,'raw')]:
    dd=pd.DataFrame({'p':price.shift(),'a':abs(price/price.shift()-1)})
    dd=dd[(price>0)&(price.shift()>0)].dropna().loc['2000':]
    mo=dd.resample('ME').mean();m=(dd.p*dd.a).resample('ME').mean();cov=m-mo.p*mo.a
    P=mo.p.mean();A=mo.a.mean()
    C=np.array([A*(mo.p-P),P*(mo.a-A),(mo.p-P)*(mo.a-A)+cov])
    assert np.max(abs(C.sum(0)+P*A-m))<1e-10
    C=mask(C,mo.index,tr);y=mask(m.values,mo.index,tr)
    # Linear detrend and taper commute with summation; retain cross terms.
    Z=np.fft.rfft(signal.detrend(C,axis=1)*signal.get_window('hann',len(m)),n=4096,axis=1)[:,1:]
    Zt=np.fft.rfft(signal.detrend(y)*signal.get_window('hann',len(m)),n=4096)[1:]
    assert np.max(abs(Z.sum(0)-Zt))<1e-8
    total=np.sum(abs(Zt[BAND])**2);terms={}
    names=['level','proportional','interaction']
    for i in range(3):terms[names[i]]=float(np.sum(abs(Z[i,BAND])**2)/total)
    for i,j in [(0,1),(0,2),(1,2)]:terms[names[i]+' x '+names[j]]=float(2*np.real(np.sum(Z[i,BAND]*Z[j,BAND].conj()))/total)
    assert abs(sum(terms.values())-1)<1e-8
    decomp.append(dict(asset=asset,treatment=tr,matched_S=float(band(y)),fractions=terms,
                       identity_max_error=float(np.max(abs(C.sum(0)+P*A-y)))))
dump('decomposition.json',decomp);log('decomposition complete')

# Cross-asset comparison with all six hypotheses retained.
cross=[]
names=[('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv'),
       ('Natural gas','DHHNGSP.csv'),('Heating oil','DHOILNYH.csv'),('Gasoline','DGASNYH.csv'),('Propane','DPROPANEMBTX.csv')]
for ai,(asset,fn) in enumerate(names):
    price=load(fn);m=price.diff().abs().dropna().loc['2000':].resample('ME').mean()
    missing=m.index[m.isna()].strftime('%Y-%m').tolist()
    # Preserve calendar time. Apply the same documented missing-month interpolation
    # to observed and simulated paths; never squeeze out March 2004 in natural gas.
    m=m.interpolate();so=float(band(m.values))
    if asset in ['WTI','Brent']:
        row=next(r for r in ROWS if r['asset']==asset and r['model']=='GARCH' and r['treatment']=='raw').copy()
        row.pop('model');row.pop('treatment')
    else:
        res,idx,meta=fit(price)
        if meta['persistence']>=1:
            row=dict(asset=asset,S=so,parameters=meta,p=None,
                     limitation='Fitted persistence at or above one; stationary-variance GARCH null not simulated')
        else:
            sim=simulate_returns(res.params,len(idx),B,43001+ai);mm,mi=agg(own_moves(sim),idx)
            if missing:mm=pd.DataFrame(mm.T,index=mi).reindex(m.index).interpolate().values.T
            row=dict(asset=asset,S=so,parameters=meta,**mc(band(mm),so))
    row['n_months']=len(m);row['missing_months_interpolated']=missing;cross.append(row)
    log('cross',asset,row['p'])
for row,padj in zip(cross,holm([r['p'] if r['p'] is not None else 1 for r in cross])):
    row['p_holm_six_assets']=float(padj) if row['p'] is not None else None
dump('cross_assets.json',cross)

# Chronology and parameter uncertainty in a renewal benchmark.
chron=[]
for masked in [False,True]:
    full=WTI.diff().abs().dropna().resample('ME').mean()
    if masked:full=pd.Series(mask(full.values,full.index,'mar_jun'),index=full.index)
    for smooth in [3,6,12]:
        smo=full.rolling(smooth,center=True,min_periods=max(2,smooth//2)).mean()
        for distance in [12,18,24,30]:
            for prom in [.25,.5,1.]:
                ix,_=find_peaks(smo.values,distance=distance,prominence=prom*smo.std())
                ix=ix[smo.index[ix].year>=2000];dt=smo.index[ix];yrs=np.asarray(dt.year+(dt.month-.5)/12,dtype=float)
                X=np.c_[np.ones(len(dt)),np.arange(len(dt))];beta=np.linalg.lstsq(X,yrs,rcond=None)[0]
                resid=np.asarray(yrs-X@beta);sd=np.sqrt(sum(resid**2)/(len(dt)-2))
                row=dict(masked=masked,smoothing=smooth,separation=distance,prominence=prom,n=len(dt),
                         slope=beta[1],resid_sd=sd,next=float(np.array([1,len(dt)])@beta),peaks=dt.strftime('%Y-%m').tolist())
                if (smooth,distance,prom)==(6,24,.5):
                    intervals=np.diff(yrs);n=len(intervals);next_=yrs[-1]+intervals.mean()
                    se=intervals.std(ddof=1)*np.sqrt(1+1/n)
                    row['renewal_next']=next_;row['renewal_PI95']=(next_+np.array([-1,1])*stats.t.ppf(.975,n-1)*se).tolist()
                    row['renewal_PI68']=(next_+np.array([-1,1])*stats.t.ppf(.84,n-1)*se).tolist()
                chron.append(row)
dump('chronology.json',chron)

# Endpoint and wavelet cone-of-influence audit without refitting nulls.
endpoints=[]
for asset,fn in [('WTI','DCOILWTICO_verified.csv'),('Brent','DCOILBRENTEU.csv')]:
    price=load(fn,end='2026-09-30')
    for end in ['2026-08-31','2026-09-29','2026-09-30']:
        m=price.loc[:end].diff().abs().dropna().loc['2000':].resample('ME').mean()
        for tr in ['raw','mar_jun']:
            x=mask(m.values,m.index,tr);P=spec(x)
            endpoints.append(dict(asset=asset,end=end,treatment=tr,S=float(band(x)),dominant=float(PER[DEN][np.argmax(P[DEN])]),last_value=float(m.iloc[-1])))
dump('endpoint_sensitivity.json',endpoints)
log('all spectral analyses complete')
