"""Observed WTI and Brent spectral contributions in dollar units.

python band_power_components.py PATH/TO/WTI_volatility_rhythm_replication_v1.0.zip > band_power_components.csv
"""
import argparse
import csv
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram

FS = 12.0     # monthly observations per year
NFFT = 4096

def contributions(monthly):
    values = monthly.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite monthly value")
    x = detrend(values, type="linear")
    # Explicit periodic Hann window; density scaling is per cycle/year.
    taper = np.hanning(len(x) + 1)[:-1]
    f, density = periodogram(x, fs=FS, window=taper, nfft=NFFT,
                             detrend=False, return_onesided=True, scaling="density")
    width = FS / NFFT
    focal = (f >= 1/4.5) & (f <= 1/3)
    tested = (f >= 1/12) & (f <= 1)
    band, other = [width*density[mask].sum() for mask in (focal, tested & ~focal)]
    return band, other, band+other, band/(band+other)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    input_path = parser.parse_args().archive
    output = csv.writer(sys.stdout,lineterminator="\n")
    output.writerow(["market","start","end","months","covid_treatment","power_3_to_4p5_years",
                     "power_other_1_to_12_years","power_total_1_to_12_years","band_share"])
    with ZipFile(input_path) as archive:
        for asset, start_pre in (("wti","1986-01"),("brent","1987-06")):
            paths = [name for name in archive.namelist()
                     if '/data/'+asset+'_daily_' in name and '__MACOSX' not in name]
            if len(paths) != 1:
                raise ValueError("Expected one price CSV for "+asset)
            daily = pd.to_numeric(pd.read_csv(archive.open(paths[0]),index_col=0,
                                   parse_dates=True).iloc[:,0],errors="coerce").dropna()
            monthly = daily.diff().abs().resample("MS").mean()
            for start,end,treat in [(start_pre,"1999-12","raw"),
                                    ("2000-01","2026-09","raw"),
                                    ("2000-01","2026-09","interp_Mar-Jun2020")]:
                m = monthly.loc[start:end].copy()
                if treat != "raw":
                    m.loc["2020-03":"2020-06"] = np.nan
                    m = m.interpolate()
                output.writerow([asset.upper(),start,end,len(m),treat,
                                 *[f"{v:.10f}" for v in contributions(m)]])

if __name__ == "__main__":
    main()
