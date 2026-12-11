import numpy as np,pandas as pd
from scipy import signal,optimize,special
import sys
from zipfile import ZipFile
from pathlib import Path
z=ZipFile(sys.argv[1])
f=next(n for n in z.namelist() if '/data/wti_daily' in n and '__MAC' not in n)
price=pd.read_csv(z.open(f),index_col=0,parse_dates=True).iloc[:,0].dropna()
r=np.log(price.where(price>0)).diff().dropna().loc['2000':]
y=(100*r).clip(*(100*r).quantile([.0005,.9995])).to_numpy()
# initialize conditional variance from first 75 squared deviations with 0.94 weights, as in arch.
w=.94**np.arange(75); w/=sum(w); bc=w@((y-y.mean())[:75]**2)
def ll(param):
 mu,omega,a,b,nu=param
 if not(0<a and 0<b and a+b<1 and omega>0 and nu>2): return 1e8
 eps=y-mu; h=signal.lfilter([1],[1,-b],omega+a*np.r_[bc,eps[:-1]**2],zi=[b*bc])[0]
 const=special.gammaln((nu+1)/2)-special.gammaln(nu/2)-.5*np.log(np.pi*(nu-2))
 return -len(h)*const+.5*np.log(h).sum()+((nu+1)/2)*np.log1p(eps**2/(h*(nu-2))).sum()
fit=optimize.minimize(ll,[.03,.06,.09,.89,6],method='Nelder-Mead',options={'maxiter':1800,'xatol':1e-9,'fatol':1e-7})
print('fit',fit.success,fit.x,'persistence',sum(fit.x[2:4]),flush=True)
mu,o,a,b,nu=fit.x
month=(r.index.year-2000)*12+r.index.month-1
starts=np.r_[0, np.where(np.diff(month))[0]+1]; nobs=np.diff(np.r_[starts,len(month)])
obs=price.diff().abs().resample('MS').mean().loc['2000':]; obs.loc['2020-03':'2020-06']=np.nan;obs=obs.interpolate()
freq=np.arange(4096//2+1)*12/4096
f1=(freq>=1/4.5)&(freq<=1/3);f2=(freq>=1/12)&(freq<=1)
def stat(m):
 m=(signal.detrend(m,axis=1))*signal.windows.hann(len(obs),sym=False)
 p=np.abs(np.fft.rfft(m,4096,axis=1))**2
 return p[:,f1].sum(axis=1)/p[:,f2].sum(axis=1)
sobs=stat(obs.to_numpy()[None,:])[0];print('s observed', sobs,flush=True)
rng=np.random.default_rng(20261201); sts={'pathwise':[],'zero_drift':[],'fitted_drift':[]}
B=200; n=len(r); k=(2020-2000)*12+2
for batch in range(25):
 z=rng.standard_t(nu,(n+500,B))*np.sqrt((nu-2)/nu)
 h=np.full(B,o/(1-a-b));e=np.empty((n,B))
 for i,row in enumerate(z):
  shock=np.sqrt(h)*row
  h=o+a*shock**2+b*h
  if i>=500:e[i-500]=shock
 d=e.T/100.
 for kind,move in [('pathwise',d-d.mean(axis=1)[:,None]),('zero_drift',d),('fitted_drift',d+mu/100)]:
  cum=np.cumsum(move,axis=1); mx=cum.max(axis=1); pr=np.exp(cum-mx[:,None]); ds=np.abs(np.diff(np.concatenate([np.exp(-mx)[:,None],pr],axis=1),axis=1));m=np.add.reduceat(ds,starts,axis=1)/nobs
  for j in range(4):m[:,k+j]=(1-(j+1)/5)*m[:,k-1]+((j+1)/5)*m[:,k+4]
  sts[kind].extend(stat(m))
for kind,st in sts.items():
 st=np.array(st); print(kind, len(st),np.count_nonzero(st>=sobs),np.quantile(st,.95),(1+np.count_nonzero(st>=sobs))/(len(st)+1))
for c in ['zero_drift','fitted_drift']:
 diff=1.*(np.array(sts[c])>=sobs)-1.*(np.array(sts['pathwise'])>=sobs); print('paired delta and SE',c,diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff)))
