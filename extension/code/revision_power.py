"""Model-conditional calibration of two alternative 14-year power designs."""
from revision_common import *
import time
T=time.time()
def log(*x):print(round(time.time()-T,1),*x,flush=True)
price=load('wti_daily_FRED_DCOILWTICO.csv');obs_m=monthly_observed(price)
target=float(band(mask(obs_m.values,obs_m.index,'mar_jun')));B=NREP

def calibrate(statfun):
    grid=np.arange(0,4.0001,.2);values=[]
    for a in grid:
        med=float(np.median(statfun(a)));values.append((float(a),med))
        if med>=target:break
    if values[-1][1]<target:raise ValueError('No target match on declared amplitude range 0..4')
    lo=values[-2][0] if len(values)>1 else 0;hi=values[-1][0]
    for _ in range(12):
        mid=(lo+hi)/2;med=float(np.median(statfun(mid)))
        if med<target:lo=mid
        else:hi=mid
    a=(lo+hi)/2
    return a,dict(target_S=target,grid=values,calibrated_amplitude=a,calibration_median_S=float(np.median(statfun(a))))

# Monthly log-index design: common AR dynamics at each sample length.
sv=readold('monthly_sieve.json')[0];beta=np.array(sv['params']);p=sv['order']
x=np.log(mask(obs_m.values,obs_m.index,'mar_jun'))
X=np.column_stack([np.ones(len(x)-12)]+[x[12-j:len(x)-j] for j in range(1,p+1)])
resid=x[12:]-X@beta;resid-=resid.mean()
def arpaths(n,seed):
    rng=np.random.default_rng(seed);out=np.full((B,1000+n+p),x.mean())
    for j in range(p,out.shape[1]):out[:,j]=beta[0]+sum(beta[k]*out[:,j-k] for k in range(1,p+1))+rng.choice(resid,B)
    return out[:,-n:],rng.uniform(0,2*np.pi,(B,1))
base,phase=arpaths(321,500001);wave=np.sin(2*np.pi*np.arange(321)[None,:]/42+phase)
def arstat(a):return band(mask(np.exp(base+a*wave),obs_m.index,'mar_jun'))
amp,cal=calibrate(arstat);cal.update(design='Monthly log AR2',amplitude_units='log monthly absolute-change index',parameters=sv['params'],n_calibration=B)
results=[]
for wi,n in enumerate([168,321]):
    u,ph=arpaths(n,501001+wi);v,_=arpaths(n,502001+wi)
    dates=pd.date_range('1986-01-31' if n==168 else '2000-01-31',periods=n,freq='ME')
    tr='raw' if n==168 else 'mar_jun'
    s0=band(mask(np.exp(v),dates,tr));crit=float(np.quantile(s0,.95))
    sa=band(mask(np.exp(u+amp*np.sin(2*np.pi*np.arange(n)[None,:]/42+ph)),dates,tr))
    nullcheck=band(mask(np.exp(u),dates,tr));power=float(np.mean(sa>crit))
    results.append(dict(design=cal['design'],n_months=n,amplitude=amp,median_S=float(np.median(sa)),power=power,
        mc_se=float(np.sqrt(power*(1-power)/B)),null_size_check=float(np.mean(nullcheck>crit)),critical_S=crit,
        n_evaluation=B,n_null_calibration=B,mask=tr))
log('Monthly calibration complete',amp)
dump('calibrated_power.json',dict(calibrations=[cal],evaluations=results))

# Daily design: same fitted GARCH at both lengths, calendar-time log-variance modulation.
fitr,idx,meta=fit(price);preidx=np.log(price.where(price>0)).diff().dropna().loc['1986':'1999'].index
def daily_bank(idx,seed):
    ret=simulate_returns(fitr.params,len(idx),B,seed)
    phase=np.random.default_rng(seed+1).uniform(0,2*np.pi,(B,1))
    t=np.array([(d-pd.Timestamp('2000-01-01')).days/365.2425 for d in idx])
    return ret,np.sin(2*np.pi*t[None,:]/3.5+phase)
ret,wave=daily_bank(idx,510001)
def dailystat(a):
    rr=ret*np.exp(.5*a*wave);rr-=rr.mean(1,keepdims=True)
    mm,dates=agg(own_moves(rr),idx);return band(mask(mm,dates,'mar_jun'))
damp,dcal=calibrate(dailystat);dcal.update(design='Daily GARCH with log-variance modulation',
    amplitude_units='log multiplicative daily variance',parameters=meta,n_calibration=B)
log('Daily calibration complete',damp)
for wi,ii in enumerate([preidx,idx]):
    rr,w=daily_bank(ii,511001+100*wi);nn,_=daily_bank(ii,512001+100*wi)
    tr='raw' if wi==0 else 'mar_jun';a=rr*np.exp(.5*damp*w);a-=a.mean(1,keepdims=True)
    mm,dates=agg(own_moves(a),ii);m0,_=agg(own_moves(nn),ii);mb,_=agg(own_moves(rr),ii)
    crit=float(np.quantile(band(mask(m0,dates,tr)),.95));ss=band(mask(mm,dates,tr));power=float(np.mean(ss>crit))
    results.append(dict(design=dcal['design'],n_months=len(dates),amplitude=damp,median_S=float(np.median(ss)),power=power,
        mc_se=float(np.sqrt(power*(1-power)/B)),null_size_check=float(np.mean(band(mask(mb,dates,tr))>crit)),
        critical_S=crit,n_evaluation=B,n_null_calibration=B,mask=tr))
dump('calibrated_power.json',dict(calibrations=[cal,dcal],evaluations=results,
    limitation='Matching one statistic does not identify a unique DGP or amplitude. Masking differs by historical window; amplitudes in the two models have different units.'))
pd.DataFrame(results).to_csv(OUT/'calibrated_power.csv',index=False)
log('All calibrated power complete')
