"""Block nulls, illustrative power, wavelet reliability and audit of old extensions."""
from common import *
from arch.univariate import FIGARCH
import ast, time
T=time.time()
def log(*x):print(round(time.time()-T,1),*x,flush=True)
B=1999;blockrows=[];figfits=[]
for ai,(asset,fn) in enumerate([('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv')]):
    price=load(fn);rr=np.log(price.where(price>0)).diff().dropna().loc['2000':]
    lagp=price.shift().reindex(rr.index).values
    daily=price.diff().abs().dropna().loc['2000':];m=daily.resample('ME').mean()
    x=(rr*100).clip((rr*100).quantile(.0005),(rr*100).quantile(.9995))
    with warnings.catch_warnings(record=True) as ww:
        fr=arch_model(x,vol='FIGARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off')
    figfits.append(dict(asset=asset,params=fr.params.to_dict(),converged=fr.convergence_flag==0,
                        warnings=[str(w.message) for w in ww],simulation_rerun=False))
    for L in [63,252,504]:
        rng=np.random.default_rng(51000+ai*1000+L);ii=stationary_indices(len(rr),B,L,rng)
        ret=rr.values[ii];ret-=ret.mean(1,keepdims=True)
        mm,dates=agg(lagp*abs(np.expm1(ret)),rr.index)
        for tr in (['mar_jun','raw'] if asset=='WTI' else ['raw']):
            so=float(band(mask(m.values,m.index,tr)));sn=band(mask(mm,dates,tr))
            blockrows.append(dict(asset=asset,treatment=tr,block_length_days=L,S=so,**mc(sn,so)))
        log(asset,L)
dump('block_nulls.json',blockrows);dump('figarch_fit_audit.json',figfits)

# Finite-sample power is design-specific. No observed S-to-amplitude inversion.
sv=json.loads((OUT/'monthly_sieve.json').read_text())[0];beta=np.array(sv['params'])
price=load('wti_daily_FRED_DCOILWTICO.csv');m=price.diff().abs().dropna().loc['2000':].resample('ME').mean()
x=np.log(mask(m.values,m.index,'mar_jun'));p=sv['order']
X=np.column_stack([np.ones(len(x)-12)]+[x[12-j:len(x)-j] for j in range(1,p+1)])
e=x[12:]-X@beta;e-=e.mean();power=[]
for wi,(label,n) in enumerate([('14 years',168),('26.75 years',321)]):
    rng=np.random.default_rng(6001+wi);N=1999;sim=np.full((2*N,1000+n+p),x.mean())
    for j in range(p,sim.shape[1]):sim[:,j]=beta[0]+sum(beta[k]*sim[:,j-k] for k in range(1,p+1))+rng.choice(e,2*N)
    base=sim[:,-n:];crit=float(np.quantile(band(np.exp(base[:N])),.95))
    phase=rng.uniform(0,2*np.pi,N)[:,None];t=np.arange(n)
    for A in [0,.25,.5,.75,1.]:
        yy=np.exp(base[N:]+A*np.sin(2*np.pi*t/42+phase));rate=float(np.mean(band(yy)>crit))
        power.append(dict(window=label,n_months=n,log_amplitude=A,power=rate,
                          mc_se=float(np.sqrt(rate*(1-rate)/N)),replicates=N,critical=crit))
dump('power.json',power)

# Reuse only the supplied wavelet function, not the executable analysis pipeline.
source=ROOT.parent/'upstream'/'wavelet.py'
tree=ast.parse(source.read_text());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='wavelet')
scope=dict(np=np,chi2=stats.chi2,BAND=(3.,4.5),detrend=lambda y:signal.detrend(y))
exec(compile(ast.Module(body=[node],type_ignores=[]),'original_wavelet','exec'),scope)
full=price.diff().abs().dropna().resample('ME').mean();full=pd.Series(mask(full.values,full.index,'mar_jun'),index=full.index)
w=scope['wavelet'](full);wr=[]
for edge in [3.75,float(max(w['periods'][(w['periods']>=3)&(w['periods']<=4.5)])),4.5]:
    for start,end in [('1986','1999'),('2000','2026')]:
        pick=(full.index.year>=int(start))&(full.index.year<=int(end));reliable=pick&(w['coi']>=edge);sig=w['bavg']>w['sigb']
        wr.append(dict(window=start+'-'+end,coi_cutoff_years=edge,reliable_months=int(reliable.sum()),
                       significant_months=int((sig&reliable).sum()),fraction=float(np.mean(sig[reliable])),
                       reliable_start=str(full.index[reliable][0].date()),reliable_end=str(full.index[reliable][-1].date())))
dump('wavelet_reliability.json',wr)

# OVX: level of implied volatility, not absolute change in OVX.
if (DATA/'OVXCLS.csv').is_file():
    ovx=load('OVXCLS.csv').resample('ME').mean();n=len(ovx)
    obs=float(band(ovx.values));z=signal.detrend(ovx.values);a=np.corrcoef(z[:-1],z[1:])[0,1]
    rng=np.random.default_rng(71004);sim=signal.lfilter([1],[1,-a],rng.normal(size=(B,n+1000)),axis=1)[:,-n:]
    dump('ovx.json',dict(start=str(ovx.index[0].date()),end=str(ovx.index[-1].date()),n_months=n,
                         S=obs,ar1=float(a),**mc(band(sim),obs)))
else:
    print('Optional OVX sensitivity skipped: local frozen OVXCLS.csv not supplied.', flush=True)

# Gap-aware sensitivity: do not label a multiweek difference a daily change.
gaps=[]
for asset,fn in [('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv'),('Natural gas','DHHNGSP.csv')]:
    q=load(fn);gap=q.index.to_series().diff().dt.days
    for cutoff in [None,7,4]:
        dp=q.diff().abs()
        if cutoff:dp=dp.where(gap<=cutoff)
        m=dp.loc['2000':].resample('ME').mean();missing=m.index[m.isna()].strftime('%Y-%m').tolist();m=m.interpolate()
        for tr in (['raw','mar_jun'] if asset=='WTI' else ['raw']):
            gaps.append(dict(asset=asset,max_gap_days=cutoff,treatment=tr,S=float(band(mask(m.values,m.index,tr))),
                             excluded_days=int(((gap>cutoff)&(gap.index.year>=2000)).sum()) if cutoff else 0,
                             missing_months_interpolated=missing))
dump('gap_sensitivity.json',gaps)
log('additional checks complete')
