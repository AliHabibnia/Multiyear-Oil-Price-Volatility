"""Usage: python reproduce.py path/to/WTI_volatility_rhythm_replication_v1.0.zip > shares.csv"""
import csv
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram

def share(monthly):
    x = detrend(monthly.to_numpy(), type='linear')
    f, s = periodogram(x, fs=12, window='hann', nfft=4096, detrend=False)
    return s[(f >= 1/4.5) & (f <= 1/3)].sum() / s[(f >= 1/12) & (f <= 1)].sum()

def run(archive):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['market','treatment','end','months','mean_abs_daily','mean_sq_daily','abs_month_end_change'])
    with ZipFile(archive) as z:
        for name in ('brent', 'wti'):
            matches = [n for n in z.namelist() if f'/data/{name}_daily_' in n and '__MACOSX' not in n]
            if len(matches) != 1:
                raise ValueError(f'Expected one frozen daily file for {name}, found {len(matches)}')
            p = pd.to_numeric(pd.read_csv(z.open(matches[0]),index_col=0,parse_dates=True).iloc[:,0],
                              errors='coerce').dropna().sort_index()
            change = p.diff()
            series = pd.concat([change.abs().resample('MS').mean(), change.pow(2).resample('MS').mean(),
                                p.resample('MS').last().diff().abs()], axis=1)
            for treatment in (['raw','interpolated'] if name=='wti' else ['raw']):
                for end in ('2026-09','2026-08'):
                    y = series.loc['2000-01':end].copy()
                    if treatment == 'interpolated':
                        y.loc['2020-03':'2020-06',:]=np.nan
                        y=y.interpolate()
                    if y.isna().any().any():
                        raise ValueError('Unexpected missing monthly values')
                    writer.writerow([name,treatment,end,len(y),*[f'{share(y.iloc[:,i]):.10f}' for i in range(3)]])
if __name__=='__main__':
    run(sys.argv[1])
