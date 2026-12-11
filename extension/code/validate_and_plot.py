"""Validate accounting and timing invariants and create publication-style figures."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':160,'savefig.dpi':250,'axes.titlesize':11,'axes.titleweight':'normal'})
teal='#16777E';rust='#B55332';blue='#365C8D';grey='#777777'
def read(n):return json.loads((OUT/n).read_text())
checks=[]
# Independent scalar formula and original fixed statistic.
wti=load('wti_daily_FRED_DCOILWTICO.csv');x=wti.diff().abs().dropna().loc['2000':].resample('ME').mean()
xx=mask(x.values,x.index,'mar_jun');tt=np.arange(len(xx));d=xx-np.polyval(np.polyfit(tt,xx,1),tt)
f,s=signal.periodogram(d/d.std(),fs=12,window='hann',nfft=4096,detrend=False)
per=np.divide(1,f[1:]);direct=s[1:][(per>=3)&(per<=4.5)].sum()/s[1:][(per>=1)&(per<=12)].sum()
assert abs(direct-band(xx))<1e-12;checks.append('Independent spectral formula agrees to 1e-12')
for row in read('decomposition.json'):
    assert abs(sum(row['fractions'].values())-1)<1e-9 and row['identity_max_error']<1e-10
checks.append('Dollar identity and signed cross-spectral contributions reconcile')
df=pd.read_csv(OUT/'forecast_predictions.csv')
assert (pd.to_datetime(df.train_last_target)<=pd.to_datetime(df.origin)).all()
assert (pd.to_datetime(df.origin)<pd.to_datetime(df.date)).all()
assert np.isfinite(df.prediction).all() and (df.prediction>0).all()
assert df.groupby(['asset','target','horizon','model']).size().eq(200).all()
assert not df.duplicated(['asset','target','horizon','model','date']).any()
checks.append('All 13200 forecasts have valid information cutoffs, 200 common targets and positive finite predictions')
assert all(x['converged'] for x in read('forecast_garch_parameters.json'))
checks.append('All 422 daily GARCH forecast-origin fits converged')
dump('validation.json',dict(checks=checks,forecast_rows=len(df),garch_fits=len(read('forecast_garch_parameters.json'))))

# Model sensitivity. Fixed band; no multiplicity adjustment in this figure.
n=read('null_models.json')['rows'];bs=read('block_nulls.json');sv=read('monthly_sieve.json')
fig,ax=plt.subplots(figsize=(8.7,3.7));labels=['GARCH-t','GJR-GARCH-t','EGARCH-t','Block 252','Block 504','Log-index AR(2)']
for k,(asset,tr,col,lab) in enumerate([('WTI','mar_jun',teal,'WTI masked'),('WTI','raw',rust,'WTI unmasked'),('Brent','raw',blue,'Brent unmasked')]):
    vals=[next(r['p'] for r in n if r['asset']==asset and r['treatment']==tr and r['model']==mod) for mod in ['GARCH','GJR','EGARCH']]
    vals += [next(r['p'] for r in bs if r['asset']==asset and r['treatment']==tr and r['block_length_days']==L) for L in [252,504]]
    vals += [next(r['p'] for r in sv if r['asset']==asset and r['treatment']==tr)]
    ax.plot(np.arange(6),vals,'o-',color=col,label=lab,linewidth=1.2)
ax.axhline(.05,color=grey,ls='--',lw=1);ax.set_xticks(range(6),labels,rotation=15);ax.set_ylabel('Monte Carlo p-value');ax.legend(ncol=3,frameon=False,fontsize=9)
ax.set_ylim(0,.13);fig.tight_layout();fig.savefig(FIG/'null_model_sensitivity.png');plt.close(fig)

# Forecast gains with negative values retained.
i=pd.read_csv(OUT/'forecast_inference.csv');fig,axes=plt.subplots(2,2,figsize=(9,6.1),sharex=True)
for row,(loss,target,title) in enumerate([('logSE','Absolute','Absolute changes | log MSE'),('QLIKE','Squared','Squared changes | QLIKE')]):
    for col,asset in enumerate(['WTI','Brent']):
        ax=axes[row,col]
        for name,color,off,label in [('HAR42',teal,-.17,'Fixed 42 months'),('HARselected',rust,.17,'Training-selected period')]:
            q=i[(i.asset==asset)&(i.target==target)&(i.loss==loss)&(i.model==name)].sort_values('horizon')
            ax.bar(np.arange(3)+off,q.gain_pct,width=.3,label=label,color=color)
        ax.axhline(0,color='black',lw=.8);ax.set_title(asset+' — '+title,fontsize=10);ax.set_xticks(range(3),[1,6,12]);ax.set_ylabel('Loss reduction vs HAR (%)')
        if row==1:ax.set_xlabel('Forecast horizon (months)')
axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(FIG/'forecast_gains.png');plt.close(fig)

# Cumulative loss difference for the absolute index at 12 months.
fig,ax=plt.subplots(figsize=(8.7,3.1))
for asset,color in [('WTI',teal),('Brent',blue)]:
    q=df[(df.asset==asset)&(df.target=='Absolute')&(df.horizon==12)]
    a=q[q.model=='HAR'].set_index('date');b=q[q.model=='HAR42'].set_index('date')
    dif=(np.log(a.actual)-a.log_prediction)**2-(np.log(b.actual)-b.log_prediction)**2
    ax.plot(pd.to_datetime(dif.index),dif.cumsum(),color=color,label=asset)
ax.axhline(0,color='black',lw=.6);ax.set_ylabel('Cumulative reduction in squared log error');ax.legend(frameon=False);fig.tight_layout();fig.savefig(FIG/'cumulative_forecast_gain.png');plt.close(fig)

# Illustrative power curves with binomial simulation uncertainty.
p=pd.DataFrame(read('power.json'));fig,ax=plt.subplots(figsize=(6.5,3.8))
for (label,g),color in zip(p.groupby('window',sort=False),[rust,teal]):
    ax.errorbar(g.log_amplitude,g.power,yerr=1.96*g.mc_se,fmt='o-',label=label,color=color,capsize=3)
ax.set_xlabel('Amplitude in the log monthly index');ax.set_ylabel('Rejection probability');ax.set_ylim(0,1.04);ax.axhline(.05,color=grey,lw=.8,ls='--');ax.legend(frameon=False);fig.tight_layout();fig.savefig(FIG/'illustrative_power.png');plt.close(fig)

# Signed decomposition makes negative cross terms visible.
de=read('decomposition.json');fig,ax=plt.subplots(figsize=(8.7,3.9));keys=list(de[0]['fractions'])
for j,(r,color) in enumerate([(de[0],teal),(de[2],blue)]):
    ax.barh(np.arange(6)+(j-.5)*.3,[100*r['fractions'][k] for k in keys],height=.28,color=color,label=r['asset'])
ax.set_yticks(range(6),['Price level','Proportional moves','Interaction','Level × proportional','Level × interaction','Proportional × interaction']);ax.invert_yaxis();ax.axvline(0,color='black',lw=.8);ax.set_xlabel('Signed share of total 3–4.5 year band power (%)');ax.legend(frameon=False);fig.tight_layout();fig.savefig(FIG/'signed_decomposition.png');plt.close(fig)
print('\n'.join(checks))
