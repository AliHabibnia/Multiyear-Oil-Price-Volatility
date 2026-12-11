"""Compute observed spectral shares and maxima from the two frozen series."""
import sys, numpy as np, pandas as pd
from zipfile import ZipFile
from scipy import signal
z=ZipFile(sys.argv[1])
for name in ['wti','brent']:
    f=next(n for n in z.namelist() if '/data/'+name+'_daily' in n and '__MAC' not in n)
    p=pd.to_numeric(pd.read_csv(z.open(f),index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna()
    monthly=p.diff().abs().resample('MS').mean().loc['2000':]
    for raw in ([True,False] if name=='wti' else [True]):
        a=monthly.copy()
        if not raw:
            a.loc['2020-03':'2020-06']=np.nan; a=a.interpolate()
        for end in ['2025-12','2026-09']:
            x=signal.detrend(a.loc[:end].to_numpy());f,power=signal.periodogram(x,fs=12,window='hann',detrend=False,nfft=4096)
            b=(f>=1/4.5)&(f<=1/3); big=(f>=1/12)&(f<=1)
            print(name,'raw' if raw else 'interpolated',end,'S=',power[b].sum()/power[big].sum(),'max (y)=',1/f[big][power[big].argmax()],'within-band (y)=',1/f[b][power[b].argmax()])
