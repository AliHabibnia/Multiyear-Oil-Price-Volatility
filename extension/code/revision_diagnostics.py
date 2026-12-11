"""Reassess existing forecasts and verify numerical claims in the new critique."""
from revision_common import *
from scipy.stats import norm
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def hac(d,L):
    d=np.asarray(d);e=d-d.mean();n=len(d);v=e@e/n
    for j in range(1,min(L,n-1)+1):v+=2*(1-j/(L+1))*(e[j:]@e[:-j])/n
    se=np.sqrt(max(v,0)/n)
    return float(se),float(norm.sf(d.mean()/se)) if se else 1.

df=pd.read_csv(OLD/'forecast_predictions.csv');df['date']=pd.to_datetime(df.date)
df['logSE']=(np.log(df.actual)-df.log_prediction)**2
df['SE']=(df.actual-df.prediction)**2;df['AE']=abs(df.actual-df.prediction)
rat=df.actual/df.prediction;df['QLIKE']=rat-np.log(rat)-1
rows=[];stress=[];concentration=[]
for (asset,target,h),g in df.groupby(['asset','target','horizon']):
    bases=['Historical','AR1','HAR']+(['GARCH'] if target=='Squared' else [])
    for model in ['HARselected','HAR42']:
        a=g[g.model==model].set_index('date').sort_index()
        for loss in ['logSE','QLIKE','SE']:
            means={m:g[g.model==m][loss].mean() for m in bases};winner=min(means,key=means.get)
            for base in bases:
                b=g[g.model==base].set_index('date').sort_index();assert a.index.equals(b.index)
                dif=(b[loss]-a[loss]).values;se,p=hac(dif,max(12,2*h))
                cw=dif+(b.log_prediction-a.log_prediction).values**2
                cw_p=hac(cw,max(12,2*h))[1] if loss=='logSE' and base!='GARCH' else None
                rows.append(dict(asset=asset,target=target,horizon=h,model=model,baseline=base,
                    loss=loss,baseline_loss=means[base],model_loss=float(a[loss].mean()),
                    gain_pct=100*dif.mean()/means[base],hac_p=p,clark_west_p=cw_p,
                    best_noncycle_ex_post=winner,is_best_baseline=base==winner,
                    cw_status='conditional fixed-period nested comparison' if model=='HAR42' else 'diagnostic only; selected frequency not covered by standard CW theory'))
            b=g[g.model=='HAR'].set_index('date').sort_index()
            cases={'All':np.ones(len(a),bool),'2010-2019':a.index.year<2020,
                '2020-2026':a.index.year>=2020,'2021-2026':a.index.year>=2021,
                'Exclude 2020':a.index.year!=2020,
                'Exclude March-April 2020':~((a.index.year==2020)&a.index.month.isin([3,4]))}
            for label,sel in cases.items():
                bl=float(b.loc[sel,loss].mean());al=float(a.loc[sel,loss].mean())
                bm={m:float(g[(g.model==m)&g.date.isin(a.index[sel])][loss].mean()) for m in bases}
                win=min(bm,key=bm.get)
                stress.append(dict(asset=asset,target=target,horizon=h,model=model,loss=loss,period=label,
                    n=int(sel.sum()),HAR_loss=bl,model_loss=al,gain_vs_HAR=100*(1-al/bl),
                    best_noncycle_ex_post=win,best_loss=bm[win],gain_vs_best=100*(1-al/bm[win])))
            if h==12:
                dd=b[loss]-a[loss];mask2020=dd.index.year==2020
                concentration.append(dict(asset=asset,target=target,model=model,loss=loss,
                    total_loss_difference=float(dd.sum()),loss_difference_2020=float(dd[mask2020].sum()),
                    largest_absolute_months=[dict(date=str(t.date()),difference=float(v)) for t,v in dd.reindex(dd.abs().nlargest(5).index).items()]))

fixed=[r for r in rows if r['model']=='HAR42' and r['baseline']=='HAR' and r['loss']=='logSE']
for r,p in zip(fixed,holm([r['clark_west_p'] for r in fixed])):r['CW_Holm_fixed_12']=float(p)
pd.DataFrame(rows).to_csv(OUT/'forecast_rebased.csv',index=False)
pd.DataFrame(stress).to_csv(OUT/'forecast_stress_splits.csv',index=False)
dump('forecast_concentration.json',concentration)
# Bring nested inference alongside every horizon's previous HAC/block inference.
inf=pd.read_csv(OLD/'forecast_inference.csv');cw=pd.DataFrame(rows)
cw=cw[(cw.baseline=='HAR')&(cw.loss=='logSE')][['asset','target','horizon','model','CW_Holm_fixed_12']]
combined=inf.merge(cw,on=['asset','target','horizon','model'],how='left')
combined.loc[combined.loss!='logSE','CW_Holm_fixed_12']=np.nan
combined.to_csv(OUT/'forecast_inference_with_CW.csv',index=False)

plt.rcParams.update({'font.size':9,'figure.dpi':160,'savefig.dpi':240})
for rolling in [False,True]:
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for row,(target,loss,label) in enumerate([('Absolute','logSE','Absolute changes | squared log error'),('Squared','QLIKE','Squared changes | QLIKE')]):
        for col,asset in enumerate(['WTI','Brent']):
            ax=axes[row,col];g=df[(df.asset==asset)&(df.target==target)&(df.horizon==12)]
            b=g[g.model=='HAR'].set_index('date')
            for model,color,lab in [('HARselected','#aa5533','Training-selected period'),('HAR42','#187783','Fixed 42 months')]:
                a=g[g.model==model].set_index('date');di=b[loss]-a[loss]
                yy=di.rolling(60).mean() if rolling else di.cumsum()
                ax.plot(yy.index,yy.values,color=color,label=lab,lw=1.3)
            ax.axhline(0,color='gray',lw=.7);ax.axvspan(pd.Timestamp('2020-01-01'),pd.Timestamp('2021-01-01'),color='#dddddd',alpha=.6)
            ax.set_title(asset+' | '+label,fontsize=9)
            ax.set_ylabel('60-month mean loss gain' if rolling else 'Cumulative loss gain')
    axes[0,0].legend(fontsize=8,frameon=False);fig.tight_layout()
    fig.savefig(FIG/('rolling_forecast_gain.png' if rolling else 'cumulative_forecast_gain.png'));plt.close(fig)

roots=[]
for r in readold('monthly_sieve.json'):
    phi=np.array(r['params'][1:]);lam=np.roots(np.r_[1,-phi]);poly=1/lam
    f=np.linspace(0,.5,20001);density=1/abs(1-sum(phi[k]*np.exp(-2j*np.pi*f*(k+1)) for k in range(len(phi))))**2
    complexpair=bool(np.max(abs(lam.imag))>1e-10)
    roots.append(dict(asset=r['asset'],treatment=r['treatment'],intercept=r['params'][0],
      phi=phi.tolist(),companion_roots=lam.real.tolist(),ar_polynomial_roots=poly.real.tolist(),
      complex_pair=complexpair,pseudo_period_months=None if not complexpair else float(2*np.pi/abs(np.angle(lam[0]))),
      theoretical_spectral_max_cycles_per_month=float(f[density.argmax()]),p=r['p']))
dump('AR2_root_audit.json',roots)
search=readold('search_adjustment.json');z=np.load(OLD/'search_null_statistics.npz')
obs=search['baseline_adjusted_full']['statistic']
extra=mc(z['max_band'],obs)
dump('search_clarification.json',dict(original_adjusted_band_family=extra,
    global_band_search=search['band_search'],original_adjusted_full_family=search['baseline_adjusted_full'],
    global_full_family=search['full_search'],fixed_common_generator=search['fixed'],
    author_mask_statement='README explicitly states that the March-June mask was fixed before testing. No dated preregistration independently verified.',
    interpretation='The global band p=.037 is not the original band adjusted p; the full family is a sensitivity exercise, not demonstrated selection history.'))

# A symmetric interpolation sensitivity for the original monthly AR(1) generator.
ar=[]
for ai,(asset,fn) in enumerate([('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv')]):
    price=load(fn);m=monthly_observed(price)
    for ti,tr in enumerate(['raw','mar_jun']):
        x=mask(m.values,m.index,tr);u=signal.detrend(x);u=(u-u.mean())/u.std();a=np.corrcoef(u[:-1],u[1:])[0,1]
        rng=np.random.default_rng(210000+100*ai+ti);s=signal.lfilter([1],[1,-a],rng.normal(size=(NREP,200+len(x))),axis=1)[:,200:]
        obs=float(band(x))
        ar.append(dict(asset=asset,treatment=tr,phi=float(a),S=obs,untransformed=mc(band(s),obs),symmetric=mc(band(mask(s,m.index,tr)),obs)))
dump('AR1_symmetric_mask.json',ar)
dump('interval_multiplier.json',dict(central_probability=.68,df=6,t_multiplier=float(stats.t.ppf(.84,6)),
    width_ratio_to_one_se=float(stats.t.ppf(.84,6)),note='For central 68 percent rather than 68.27 percent.'))

# Descriptive essay scoring, explicitly dated and fixed before calculation.
scores=[]
for label,asset,fn,center in [('2013 essay','WTI','wti_daily_FRED_DCOILWTICO.csv','2014-01-15'),('2018 essay','Brent','brent_daily_FRED_DCOILBRENTEU.csv','2018-06-15')]:
    price=load(fn);m=price.diff().abs().dropna().resample('ME').mean();center=pd.Timestamp(center)
    for tr in ['raw','mar_jun']:
        sm=pd.Series(mask(m.values,m.index,tr),index=m.index).rolling(6,center=True,min_periods=3).mean()
        ix,_=find_peaks(sm.values,distance=24,prominence=.5*sm.std());peaks=sm.index[ix]
        near=peaks[np.argmin(abs(peaks-center))];lo=center-pd.DateOffset(months=9);hi=center+pd.DateOffset(months=9)
        scores.append(dict(essay=label,asset=asset,treatment=tr,center=str(center.date()),
             lower=str(lo.date()),upper=str(hi.date()),nearest_peak=str(near.date()),
             offset_months=(near.year-center.year)*12+near.month-center.month,
             hit=bool(((peaks>=lo)&(peaks<=hi)).any()),
             broad_2018_2019_hit=bool(((peaks.year>=2018)&(peaks.year<=2019)).any()) if label=='2018 essay' else None))
dump('essay_scores.json',scores)
print('Diagnostics complete. Root, search, forecast and essay results saved.',flush=True)
print(pd.DataFrame(rows).query("loss=='logSE' and target=='Absolute' and horizon==12 and is_best_baseline")[['asset','model','baseline','gain_pct']].to_string(index=False))
print('Original band adjusted within bands:',extra['p'])
