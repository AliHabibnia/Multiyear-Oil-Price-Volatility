"""Targeted sensitivity checks on the frozen WTI index. Supply the v1 zip as argv[1]."""
import sys
import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as archive:
    key = next(k for k in archive.namelist() if k.endswith('/wti_daily_FRED_DCOILWTICO.csv') and '__MACOSX' not in k)
    raw = pd.read_csv(archive.open(key), index_col=0, parse_dates=True).iloc[:,0].dropna()
m = raw.diff().abs().resample('MS').mean()
m.loc['2020-03':'2020-06'] = np.nan
m = m.interpolate()
for peak in [None,'2008-09','2014-12']:
    x = m.loc['2000':].copy()
    if peak is not None:
        mid=pd.Timestamp(peak)
        x.loc[mid-pd.DateOffset(months=9):mid+pd.DateOffset(months=9)] = np.nan
        x = x.interpolate()
    freq,power=periodogram(detrend(x),fs=12.,window='hann',nfft=4096,detrend=False)
    b=(freq>=1/4.5)&(freq<=1/3);w=(freq>=1/12)&(freq<=1)
    print('19-month interval centered on',peak,'S, period of maximum:',power[b].sum()/power[w].sum(),1/freq[w][power[w].argmax()])
ratio=m/m.rolling(24,min_periods=12).median().shift(1)
for length in [1,2,3]:
    before=ratio.loc['2020-12':'2022-06'].gt(1.5)
    rolling=before.rolling(length).sum().eq(length)
    first=rolling[rolling].index[0]-pd.DateOffset(months=length-1)
    print('Consecutive exceedance months:',length,'First qualifying run starts:', first.strftime('%Y-%m'))
