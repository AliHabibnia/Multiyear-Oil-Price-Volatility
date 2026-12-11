"""Reviewer diagnostic, requires numpy pandas scipy. Run from directory containing upload/."""
import numpy as np, pandas as pd, glob
import sys
from zipfile import ZipFile
from scipy.signal import lfilter,find_peaks
from collections import Counter
z=ZipFile(sys.argv[1])
f=next(n for n in z.namelist() if n.endswith('/wti_daily_FRED_DCOILWTICO.csv') and '__MACOSX' not in n)
s=pd.read_csv(z.open(f),parse_dates=[0]).set_index('observation_date').iloc[:,0].dropna().diff().abs().resample('ME').mean()
start=sum(s.index.year<2000); before=s.iloc[:start].values; post=s.iloc[start:].values.copy()
mask=np.flatnonzero((s.iloc[start:].index.year==2020) & ((s.iloc[start:].index.month>=3)&(s.iloc[start:].index.month<=6)))
def interp(x):
    x[mask]=np.linspace(x[mask[0]-1],x[mask[-1]+1],6)[1:5];return x
def getpeaks(arr):
    # 6-month centered pandas mean, t-3 .. t+2, min_periods=3 incl edges
    cs=np.r_[0,np.cumsum(arr)]; t=np.arange(len(arr)); a=(t-3).clip(0); b=(t+3).clip(max=len(arr))
    sm=(cs[b]-cs[a])/(b-a); loc=find_peaks(sm,distance=24,prominence=sm.std(ddof=1)*.5)[0]
    return loc[loc>=start]
obs=getpeaks(np.r_[before,interp(post.copy())]); gaps=np.diff(obs); print("observed:", s.index[obs].to_period('M').tolist(),gaps,np.std(gaps,ddof=1))
# Fit a stationary autoregression to interpolated post-2000 log index.
# First two post-2000 lags at forecast origin set to actual pre-2000 log index.
y=np.log(interp(post.copy())); X=np.c_[np.ones(len(y)-2),y[1:-1],y[:-2]]
theta=np.linalg.lstsq(X,y[2:],rcond=None)[0]; b0,b1,b2=theta; err=y[2:]-X@theta;err-=err.mean()
print('theta', theta); rng=np.random.default_rng(113026); nrep=20000
hist=Counter(); atmost=0; ds=[]
for i in range(nrep):
    innovations=b0+rng.choice(err,len(y),replace=True)
    u=lfilter([1.],[1.,-b1,-b2],innovations,zi=[b1*np.log(before[-1])+b2*np.log(before[-2]),b2*np.log(before[-1])])[0]
    pp=getpeaks(np.r_[before,interp(np.exp(u))]); hist[len(pp)]+=1
    if len(pp)==len(obs):
        st=np.std(np.diff(pp),ddof=1);ds.append(st); atmost+=int(st<=np.std(gaps,ddof=1)+1e-9)
print('N',nrep,'seed 113026','hist',hist,'N8',len(ds),'k',atmost,'fraction',atmost/len(ds),'quantiles',np.quantile(ds,[.1,.5,.9]))
