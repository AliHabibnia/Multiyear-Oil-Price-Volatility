"""Expanding-window direct forecasts. No full-sample transformations or masks."""
from common import *
import time
from scipy.stats import norm
T=time.time()
def log(*x):print(round(time.time()-T,1),*x,flush=True)
HORIZONS=[1,6,12];MODELS=['Historical','AR1','HAR','HAR42','HARselected']
FORE=[];GP=[]

for ai,(asset,fn) in enumerate([('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv')]):
    price=load(fn);daily=price.diff().dropna().loc['2000':]
    for target,yy in [('Absolute',daily.abs().resample('ME').mean()),('Squared',daily.pow(2).resample('ME').mean())]:
        yy=yy.loc[:'2026-08-31'];y=yy.values;z=np.log(y);n=len(y)
        har=np.column_stack([np.ones(n),z,pd.Series(z).rolling(3).mean(),pd.Series(z).rolling(12).mean()])
        for h in HORIZONS:
            for end in range(11+h,n-h):
                ti=end+h
                if yy.index[ti]<pd.Timestamp('2010-01-01'):continue
                train=np.arange(11,end-h+1);target_ix=train+h
                assert target_ix.max()<=end and ti>end
                yt=z[target_ix];fitinfo={}
                for name in MODELS:
                    period=None
                    if name=='Historical':X=har[train,:1];xf=har[end,:1]
                    elif name=='AR1':X=har[train,:2];xf=har[end,:2]
                    elif name=='HAR':X=har[train];xf=har[end]
                    else:
                        best=None
                        for per in ([42] if name=='HAR42' else range(36,55)):
                            X0=np.column_stack([har[train],np.sin(2*np.pi*target_ix/per),np.cos(2*np.pi*target_ix/per)])
                            beta=np.linalg.lstsq(X0,yt,rcond=None)[0];e=yt-X0@beta;ss=float(e@e)
                            if best is None or ss<best[0]:best=(ss,per,X0,beta)
                        _,period,X,beta=best;xf=np.r_[har[end],np.sin(2*np.pi*ti/period),np.cos(2*np.pi*ti/period)]
                    beta=np.linalg.lstsq(X,yt,rcond=None)[0];resid=yt-X@beta;logpred=float(xf@beta)
                    smear=float(np.mean(np.exp(resid)));pred=float(np.exp(logpred)*smear)
                    assert np.isfinite(pred) and pred>0
                    FORE.append(dict(asset=asset,target=target,horizon=h,model=name,origin=str(yy.index[end].date()),
                                     date=str(yy.index[ti].date()),actual=float(y[ti]),prediction=pred,
                                     log_prediction=logpred,period=period,train_n=len(train),
                                     train_last_target=str(yy.index[target_ix[-1]].date())))
        log(asset,target,'direct forecasts finished')
    # Comparable daily dollar-change GARCH forecast of the squared-dollar proxy.
    months=daily.resample('ME').mean().loc[:'2026-08-31'].index;prev=None
    for end in range(11,len(months)-1):
        eligible=[h for h in HORIZONS if end+h<len(months) and months[end+h]>=pd.Timestamp('2010-01-01')]
        if not eligible:continue
        d=daily.loc[:months[end]]
        with warnings.catch_warnings(record=True) as ww:
            res=arch_model(d,mean='Zero',vol='GARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off',starting_values=prev)
        prev=res.params.values
        GP.append(dict(asset=asset,origin=str(months[end].date()),params=res.params.to_dict(),
                       converged=res.convergence_flag==0,warnings=[str(w.message) for w in ww]))
        if res.convergence_flag!=0:continue
        fc=res.forecast(horizon=21*max(eligible),reindex=False).variance.values[-1]
        for h in eligible:
            pred=float(fc[21*(h-1):21*h].mean());dt=months[end+h]
            actual=float(daily.pow(2).resample('ME').mean().loc[dt])
            FORE.append(dict(asset=asset,target='Squared',horizon=h,model='GARCH',origin=str(months[end].date()),
                             date=str(dt.date()),actual=actual,prediction=pred,log_prediction=np.log(pred),
                             period=None,train_n=len(d),train_last_target=str(months[end].date())))
    log(asset,'GARCH finished')

df=pd.DataFrame(FORE);df.to_csv(OUT/'forecast_predictions.csv',index=False);dump('forecast_garch_parameters.json',GP)
df['logSE']=(np.log(df.actual)-df.log_prediction)**2
df['SE']=(df.actual-df.prediction)**2;df['AE']=abs(df.actual-df.prediction)
ratio=df.actual/df.prediction;df['QLIKE']=ratio-np.log(ratio)-1
summary=[]
for key,g in df.groupby(['asset','target','horizon','model']):
    summary.append(dict(zip(['asset','target','horizon','model'],key),n=len(g),RMSE=np.sqrt(g.SE.mean()),
                        MAE=g.AE.mean(),logMSE=g.logSE.mean(),QLIKE=g.QLIKE.mean()))
sd=pd.DataFrame(summary);sd.to_csv(OUT/'forecast_summary.csv',index=False)

def hac(d,L):
    d=np.asarray(d);e=d-d.mean();n=len(d);v=e@e/n
    for j in range(1,min(L,n-1)+1):v+=2*(1-j/(L+1))*(e[j:]@e[:-j])/n
    se=np.sqrt(max(v,0)/n);z=float(d.mean()/se) if se else 0
    return se,float(norm.sf(z))

inference=[]
for ai,(key,g) in enumerate(df.groupby(['asset','target','horizon'])):
    asset,target,h=key;base=g[g.model=='HAR'].set_index('date').sort_index()
    for ci,name in enumerate(['HAR42','HARselected']):
        alt=g[g.model==name].set_index('date').sort_index();assert base.index.equals(alt.index)
        for loss in ['logSE','SE','QLIKE']:
            d=(base[loss]-alt[loss]).values;se,p=hac(d,max(12,2*h));res={}
            for L in [12,24]:
                rng=np.random.default_rng(90000+ai*100+ci*10+L)
                ix=stationary_indices(len(d),4999,L,rng);boot=d[ix].mean(1)
                ci95=np.quantile(boot,[.025,.975]);pv=(1+np.sum(boot-d.mean()>=d.mean()))/5000
                res[f'block{L}_CI95']=ci95.tolist();res[f'block{L}_p']=float(pv)
            cw=None
            if loss=='logSE':
                cw=d+(base.log_prediction-alt.log_prediction).values**2
                _,cwp=hac(cw,max(12,2*h))
            inference.append(dict(asset=asset,target=target,horizon=h,model=name,loss=loss,n=len(d),
                                  gain_pct=100*d.mean()/base[loss].mean(),mean_loss_gain=float(d.mean()),
                                  hac_se=float(se),hac_p=p,clark_west_p=cwp if cw is not None else None,**res))
# Primary family: 2 assets x 2 targets x 3 horizons x 2 extensions = 24 tests.
for loss in ['logSE','SE','QLIKE']:
    subset=[r for r in inference if r['loss']==loss]
    for r,ph,pb in zip(subset,holm([r['hac_p'] for r in subset]),holm([r['block24_p'] for r in subset])):
        r['holm_hac_24']=float(ph);r['holm_block24_24']=float(pb)
dump('forecast_inference.json',inference)
pd.DataFrame(inference).to_csv(OUT/'forecast_inference.csv',index=False)
# Calendar-period diagnostics selected only on each training set.
sel=df[df.model=='HARselected'].groupby(['asset','target','horizon']).period.agg(['min','median','max'])
sel.to_csv(OUT/'selected_periods.csv')
# Pre-COVID and post-2019 performance retains every target, no deletion.
df['era']=np.where(df.date<'2020-01-01','2010-2019','2020-2026')
df.groupby(['asset','target','horizon','model','era'])[['logSE','SE','AE','QLIKE']].mean().to_csv(OUT/'forecast_by_era.csv')
log('all forecasting complete',len(df),'rows')
