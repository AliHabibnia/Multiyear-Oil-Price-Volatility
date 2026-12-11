"""Price-preserving null models (Section 3.4, Section 4.6, Table 4). Run from the code/ folder:
python price_preserving_null.py

Question tested: does the 3 to 4.5 year rhythm in the dollar index come from the path of the price level
rather than from the timing of volatility? The standard GARCH null builds its own random price path; these
nulls keep the observed price path and randomize only the proportional moves:

    simulated daily dollar move on day d = P_obs(d-1) * |exp(s_d) - 1|

  GARCH:       s = demeaned GARCH(1,1) Student-t returns fitted to the window (as in analysis_main.py)
  Permutation: s = the observed daily log returns in random order

The simulated dollar moves are aggregated, masked and analyzed exactly as the observed index. Also reports the
band share of the monthly price level itself. WTI windows are COVID-masked (2000 to 2026) as in the main
analysis; Brent is unmasked, as in Appendix A.
Writes outputs/price_preserving_results.json and outputs/price_preserving_null_shares.csv."""

import numpy as np, pandas as pd, json, warnings
from scipy import signal
from arch import arch_model
from arch.univariate import ConstantMean, GARCH, StudentsT
warnings.filterwarnings("ignore")
NREP = 1000
BAND = (3.0, 4.5)
rng = np.random.default_rng(2027)
SIMM = ConstantMean(None, volatility=GARCH(1, 0, 1), distribution=StudentsT(seed=np.random.default_rng(20271)))

def load(f):
    df = pd.read_csv(f, parse_dates=["observation_date"]); df.columns = ["date", "p"]
    df["p"] = pd.to_numeric(df["p"], errors="coerce")
    return df.dropna().set_index("date")["p"].loc[:"2026-09-30"]

def monthly(s): return s.resample("ME").mean()
def mask_covid(m, a="2020-03", b="2020-06"):
    m = m.copy(); m.loc[a:b] = np.nan; return m.interpolate()
def detrend(x):
    t = np.arange(len(x)); return x - np.polyval(np.polyfit(t, x, 1), t)
def spectrum(x):
    x = detrend(np.asarray(x, float)); x = (x - x.mean()) / x.std()
    f, P = signal.periodogram(x, fs=12.0, window="hann", nfft=4096, detrend=False)
    return f[1:], P[1:]
def band_stat(x):
    f, P = spectrum(x); per = 1 / f
    inb = (per >= BAND[0]) & (per <= BAND[1]); rg = (per >= 1) & (per <= 12)
    i = np.argmax(np.where(rg, P, -1))
    return float(P[inb].sum() / P[rg].sum()), float(per[i])
def pval(null, obs): return float((np.sum(null >= obs) + 1) / (len(null) + 1))

def run(name, p, a, b, covid):
    ok = (p > 0) & (p.shift() > 0)
    r = np.log(p.where(p > 0)).diff().where(ok).dropna()
    dP = p.diff().abs().dropna()
    prep = lambda m: (mask_covid(m) if covid else m).dropna().values
    S_obs, per_obs = band_stat(prep(monthly(dP.loc[a:b])))
    S_lvl, per_lvl = band_stat(prep(monthly(p.loc[a:b])))
    rw = r.loc[a:b]
    Pprev = p.shift(1).reindex(rw.index).values           # observed price on the previous trading day
    x = (rw * 100).clip((rw * 100).quantile(0.0005), (rw * 100).quantile(0.9995))
    res = arch_model(x, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    g, sh = [], []
    for _ in range(NREP):
        s = SIMM.simulate(res.params, nobs=len(rw), burn=500)["data"].values / 100; s = s - s.mean()
        g.append(band_stat(prep(monthly(pd.Series(Pprev * np.abs(np.expm1(s)), index=rw.index))))[0])
        q = rng.permutation(rw.values)
        sh.append(band_stat(prep(monthly(pd.Series(Pprev * np.abs(np.expm1(q)), index=rw.index))))[0])
    g, sh = np.array(g), np.array(sh)
    out = dict(series=name, window=f"{a[:4]}-{b[:4]}", masked=covid,
               S_observed=round(S_obs, 3), dominant_period_observed=round(per_obs, 2),
               S_price_level=round(S_lvl, 3), dominant_period_price_level=round(per_lvl, 2),
               p_garch_price_preserving=round(pval(g, S_obs), 3), garch_95th=round(float(np.percentile(g, 95)), 3),
               p_perm_price_preserving=round(pval(sh, S_obs), 3), perm_95th=round(float(np.percentile(sh, 95)), 3),
               garch_persistence=round(float(res.params["alpha[1]"] + res.params["beta[1]"]), 4), n_rep=NREP)
    print(out)
    return out, g, sh

wti = load("../data/wti_daily_FRED_DCOILWTICO.csv")
brent = load("../data/brent_daily_FRED_DCOILBRENTEU.csv")
jobs = [("WTI", wti, "2000-01-01", "2026-09-30", True), ("WTI", wti, "1986-01-01", "1999-12-31", False),
        ("Brent", brent, "2000-01-01", "2026-09-30", False), ("Brent", brent, "1987-06-01", "1999-12-31", False)]
results, cols = [], {}
for j in jobs:
    o, g, sh = run(*j); results.append(o)
    key = f"{o['series']}_{o['window']}"
    cols[key + "_garch"] = g; cols[key + "_perm"] = sh
json.dump(results, open("../outputs/price_preserving_results.json", "w"), indent=1)
pd.DataFrame(cols).to_csv("../outputs/price_preserving_null_shares.csv", index=False)
print("wrote outputs/price_preserving_results.json")
