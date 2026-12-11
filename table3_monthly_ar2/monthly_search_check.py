"""Rerun the 87-band WTI search under monthly persistence from the frozen inputs or either journal ZIP."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal


APPENDIX = "WTI_Brent_Replication_Appendix.zip"
COMPANION = "WTI_Brent_Habibnia_Replication_GitHub.zip"
PREFIX = "wti-brent-replication/extension/"
PILOT_SEED = 121126
BURN = 1000
BANDS = [(low, low + width) for width in (1.0, 1.5, 2.0)
         for low in np.arange(1.5, 10.01 - width, 0.25)]


def read_input(path):
    data_file = "data/wti_daily_FRED_DCOILWTICO.csv"
    grid_file = "results/search_specifications.csv"
    if isinstance(path, Path) and path.is_dir():
        prices = pd.read_csv(path / data_file, index_col=0, parse_dates=True).iloc[:, 0].dropna()
        grid = pd.read_csv(path / grid_file)
    else:
        with ZipFile(path) as archive:
            if APPENDIX in archive.namelist():
                return read_input(io.BytesIO(archive.read(APPENDIX)))
            if COMPANION in archive.namelist():
                return read_input(io.BytesIO(archive.read(COMPANION)))
            with archive.open(PREFIX + data_file) as stream:
                prices = pd.read_csv(stream, index_col=0, parse_dates=True).iloc[:, 0].dropna()
            with archive.open(PREFIX + grid_file) as stream:
                grid = pd.read_csv(stream)
    if prices.index.max() != pd.Timestamp("2026-09-29"):
        raise ValueError("Unexpected WTI vintage.")
    monthly = prices.diff().abs().resample("MS").mean().loc["2000-01":"2026-09"]
    if len(monthly) != 321 or monthly.isna().any():
        raise ValueError("The frozen window should contain 321 months.")
    grid = grid.query("start == 2000 and treatment == 'mar_jun'").set_index(["band_lo", "band_hi"])
    return monthly, grid.loc[BANDS, "S"].to_numpy()


def interpolate(values, start):
    weights = np.arange(1, 5) / 5
    left = values[..., start - 1, None]
    right = values[..., start + 4, None]
    values[..., start:start + 4] = left + (right - left) * weights
    return values


def fit_persistence(logs):
    # All candidate lag lengths use the same months, as in Supplement B.3.
    fits = []
    for order in range(1, 13):
        design = np.column_stack([np.ones(len(logs) - 12)] +
                                 [logs[12-j:len(logs)-j] for j in range(1, order+1)])
        beta = np.linalg.lstsq(design, logs[12:], rcond=None)[0]
        residual = logs[12:] - design @ beta
        n = len(residual)
        bic = n * np.log(np.mean(residual**2)) + (order + 1) * np.log(n)
        fits.append((bic, order, beta, residual - residual.mean()))
    _, order, beta, innovations = min(fits, key=lambda fit: fit[0])
    if order != 2:
        raise ValueError(f"Expected a fitted AR(2), found AR({order}).")
    return beta, innovations


def band_shares(records):
    records = np.atleast_2d(records)
    frequencies = np.fft.rfftfreq(4096, d=1/12)[1:]
    periods = 1 / frequencies
    tapered = signal.detrend(records, axis=1) * signal.windows.hann(records.shape[1], sym=False)
    power = abs(np.fft.rfft(tapered, 4096, axis=1)[:, 1:]) ** 2
    cumulative = np.column_stack([np.zeros(len(records)), np.cumsum(power, axis=1)])
    def power_between(lo, hi):
        indices = np.flatnonzero((periods >= lo) & (periods <= hi))
        return cumulative[:, indices[-1]+1] - cumulative[:, indices[0]]
    total = power_between(1, 12)
    return np.column_stack([power_between(lo, hi) / total for lo, hi in BANDS])


def pilot_bank(logs, beta, innovations, start):
    # Same seed and path order as the pilot, with independent spectral calculations.
    rng = np.random.default_rng(PILOT_SEED)
    n = 1999 + 9999
    l1 = np.full(n, logs.mean())
    l2 = l1.copy()
    paths = np.empty((n, len(logs)))
    for t in range(BURN + len(logs)):
        current = beta[0] + beta[1] * l1 + beta[2] * l2 + rng.choice(innovations, n)
        l2, l1 = l1, current
        if t >= BURN:
            paths[:, t-BURN] = current
    shares = np.vstack([band_shares(interpolate(np.exp(batch), start)) for batch in np.array_split(paths, 80)])
    return shares[:1999], shares[1999:]


def fresh_bank(seed, size, length, beta, innovations, start):
    # Independent streams for calibration and evaluation. A long burn-in removes
    # dependence on the zero initial condition used by the linear-filter implementation.
    rng = np.random.default_rng(seed)
    shares = []
    for row in range(0, size, 160):
        count = min(160, size - row)
        shocks = beta[0] + rng.choice(innovations, size=(count, BURN + length))
        paths = signal.lfilter([1.0], [1.0, -beta[1], -beta[2]], shocks, axis=1)
        levels = interpolate(np.exp(paths[:, -length:]), start)
        shares.append(band_shares(levels))
    return np.concatenate(shares)


def evaluate(observed, cal, evaluation):
    mean = cal.mean(axis=0)
    sd = cal.std(axis=0, ddof=1)
    observed_z = (observed - mean) / sd
    simulated_max = ((evaluation - mean) / sd).max(axis=1)
    focal = BANDS.index((3.0, 4.5))
    winner = int(np.argmax(observed_z))
    def upper_tail(event):
        count = int(np.sum(event))
        return {"exceedances": count, "p": (1 + count) / (1 + len(evaluation))}
    return {"calibration_paths": len(cal), "evaluation_paths": len(evaluation),
            "strongest_band_years": list(BANDS[winner]),
            "global_87_bands": upper_tail(simulated_max >= observed_z[winner]),
            "focal_adjusted_87_bands": upper_tail(simulated_max >= observed_z[focal]),
            "fixed_3_to_4_5_years": upper_tail(evaluation[:, focal] >= observed[focal])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "extension",
                        help="Extracted extension directory (default) or an original study ZIP.")
    path = parser.parse_args().source
    monthly, archived_shares = read_input(path)
    start = monthly.index.get_loc("2020-03-01")
    observed_levels = interpolate(monthly.to_numpy().copy(), start)
    observed = band_shares(observed_levels)[0]
    np.testing.assert_allclose(observed, archived_shares, atol=1e-12, rtol=0)
    logs = np.log(observed_levels)
    beta, innovations = fit_persistence(logs)
    pilot_cal, pilot_eval = pilot_bank(logs, beta, innovations, start)
    fresh_cal = fresh_bank(821673, 9999, len(logs), beta, innovations, start)
    fresh_eval = fresh_bank(587004, 19999, len(logs), beta, innovations, start)
    print(json.dumps({"same_seed_reproduction": evaluate(observed, pilot_cal, pilot_eval),
                      "fresh_larger_run": evaluate(observed, fresh_cal, fresh_eval),
                      "original_calibration_fresh_evaluation": evaluate(observed, pilot_cal, fresh_eval)},
                     indent=2))


if __name__ == "__main__":
    main()
