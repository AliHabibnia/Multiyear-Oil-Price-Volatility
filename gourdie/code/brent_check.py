"""Appendix A: Brent as an unmasked check. Run from the code/ folder after analysis_main.py: python brent_check.py
Repeats the main tests (Table 2 rows) and the peak chronology on FRED Brent spot (DCOILBRENTEU), with the same
functions, settings and seeds as analysis_main.py. Brent never traded negative, so the unmasked rows need no COVID mask.
Writes outputs/brent_results.json, outputs/brent_monthly_index.csv and outputs/FA3_brent_chronology.png."""
import numpy as np, pandas as pd, json, glob, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import chi2
from scipy.signal import find_peaks
from arch import arch_model
from arch.univariate import ConstantMean, GARCH, StudentsT
warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
NREP = 1000
BAND = (3.0, 4.5)
TEAL, RUST, DARK, GREY, GOLD = "#20808D", "#A84B2F", "#1B474D", "#9A9A94", "#D19900"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold"})
R = {}

# ---------------- data ----------------
R = {}
df = pd.read_csv("../data/brent_daily_FRED_DCOILBRENTEU.csv", parse_dates=["observation_date"]); df.columns = ["date", "p"]
df["p"] = pd.to_numeric(df["p"], errors="coerce"); p = df.dropna().set_index("date")["p"].loc[:"2026-09-30"]
real = p  # not used
r = np.log(p).diff().dropna()
dP = p.diff().abs().dropna()
R["data"] = dict(start=str(p.index[0].date()), end=str(p.index[-1].date()), n_days=int(len(p)),
                 min_price=float(p.min()), min_date=str(p.idxmin().date()))

def monthly(s): return s.resample("ME").mean()
def mask_covid(m, a="2020-03", b="2020-06"):
    m = m.copy(); m.loc[a:b] = np.nan; return m.interpolate()
def detrend(x):
    t = np.arange(len(x)); return x - np.polyval(np.polyfit(t, x, 1), t)
def spectrum(x):
    x = detrend(np.asarray(x, float)); x = (x - x.mean()) / x.std()
    f, P = signal.periodogram(x, fs=12.0, window="hann", nfft=4096, detrend=False)
    return f[1:], P[1:]
FREQ = spectrum(np.random.randn(300))[0]  # placeholder
def band_stat(x):
    f, P = spectrum(x); per = 1 / f
    inb = (per >= BAND[0]) & (per <= BAND[1]); rg = (per >= 1) & (per <= 12)
    i = np.argmax(np.where(rg, P, -1))
    return P[inb].sum() / P[rg].sum(), per[i]
def sl(s, a, b): return s.loc[a:b]

# ---------------- nulls ----------------
def fit_garch(a, b):
    x = sl(r, a, b) * 100
    x = x.clip(x.quantile(0.0005), x.quantile(0.9995))
    return arch_model(x, vol="GARCH", p=1, q=1, dist="t").fit(disp="off"), x.index
SIMM = ConstantMean(None, volatility=GARCH(1, 0, 1), distribution=StudentsT(seed=np.random.default_rng(20261)))  # seeded for exact reproducibility
def sim_returns(res, n):
    s = SIMM.simulate(res.params, nobs=n, burn=500)["data"].values / 100
    return s - s.mean()
def build(kind, s, idx, p0):
    if kind == "pct": return pd.Series(np.abs(s), index=idx)
    pr = p0 * np.exp(np.cumsum(s)); full = np.r_[p0, pr]
    d = np.abs(np.diff(full))
    if kind in ("nominal", "real"): return pd.Series(d, index=idx)
    if kind == "normalized":
        L = pd.Series(full[1:], index=idx).rolling(252 * 5, center=True, min_periods=252).mean().values
        return pd.Series(d / L, index=idx)

def null_garch(a, b, kind, covid, n=NREP, keep_spec=False):
    res, idx = fit_garch(a, b)
    base = {"nominal": p, "real": real, "normalized": p, "pct": p}[kind]
    p0 = sl(base, a, b).iloc[0]
    st, specs = [], []
    for _ in range(n):
        m = monthly(build(kind, sim_returns(res, len(idx)), idx, p0))
        if covid: m = mask_covid(m)
        x = m.dropna().values
        st.append(band_stat(x)[0])
        if keep_spec: specs.append(spectrum(x)[1])
    return np.array(st), (np.array(specs) if keep_spec else None), res.params.to_dict()

def null_ar1(x, n=NREP):
    x = detrend(np.asarray(x, float)); x = (x - x.mean()) / x.std()
    a1 = np.corrcoef(x[:-1], x[1:])[0, 1]; st = []
    for _ in range(n):
        e = rng.standard_normal(len(x) + 200); y = signal.lfilter([1], [1, -a1], e)[200:]
        st.append(band_stat(y)[0])
    return np.array(st), a1

def null_shuffle(daily, a, b, covid, n=NREP):
    v = sl(daily, a, b).dropna(); vals = v.values; st = []
    for _ in range(n):
        m = monthly(pd.Series(rng.permutation(vals), index=v.index))
        if covid: m = mask_covid(m)
        st.append(band_stat(m.values)[0])
    return np.array(st)

def pval(null, obs): return float((np.sum(null >= obs) + 1) / (len(null) + 1))

def band_peak(x):
    f, P = spectrum(x); per = 1 / f; inb = (per >= BAND[0]) & (per <= BAND[1]); return float(per[inb][np.argmax(P[inb])])
def run(a, b, covid, garch_n=NREP):
    m = monthly(sl(dP, a, b).dropna())
    if covid: m = mask_covid(m)
    x = m.values; frac, peak = band_stat(x)
    ar, a1 = null_ar1(x); g, _, gp = null_garch(a, b, "nominal", covid, garch_n)
    sh = null_shuffle(dP, a, b, covid)
    return dict(period=f"{a[:4]}-{b[:4]}", covid_masked=covid, dominant_period_yr=round(float(peak), 2),
                band_peak_yr=round(band_peak(x), 2), band_share=round(float(frac), 3), p_shuffle=round(pval(sh, frac), 3),
                p_ar1=round(pval(ar, frac), 3), ar1=round(float(a1), 2), p_garch=round(pval(g, frac), 3),
                garch_band_share_95=round(float(np.quantile(g, 0.95)), 3))

A0, A1, B1 = "1987-06-01", "2000-01-01", "2026-09-30"
R["main"] = [run(A1, B1, False), run(A1, B1, True), run(A0, "1999-12-31", False), run(A1, "2019-12-31", False, garch_n=500)]
print(pd.DataFrame(R["main"]).to_string())

def chronology(full):
    smo = full.rolling(6, center=True, min_periods=3).mean()
    pk_i, _ = find_peaks(smo.values, distance=24, prominence=smo.std() * 0.5)
    base = full.rolling(24, min_periods=12).median().shift(1); peaks = []
    for d in smo.index[pk_i]:
        w = full.loc[d - pd.DateOffset(months=18):d]; on = w[w > 1.5 * base.loc[w.index]]
        peaks.append(dict(peak=d.strftime("%Y-%m"), level=round(float(smo.loc[d]), 2), onset=(on.index[0].strftime("%Y-%m") if len(on) else "")))
    post = [q for q in peaks if q["peak"] >= "2000"]
    yrs = np.array([int(q["peak"][:4]) + (int(q["peak"][5:]) - 0.5) / 12 for q in post])
    k = np.arange(len(yrs)); c = np.polyfit(k, yrs, 1); sd = (yrs - np.polyval(c, k)).std(ddof=2); iv = np.diff(yrs)
    for q, v in zip(post[1:], iv): q["interval_yr"] = round(float(v), 2)
    return peaks, smo, dict(period=round(float(c[0]), 2), resid_sd_yr=round(float(sd), 2), next_peak=round(float(np.polyval(c, len(yrs))), 2),
                            mean_interval=round(float(iv.mean()), 2), sd_interval=round(float(iv.std(ddof=1)), 2), n_peaks_post2000=int(len(yrs)))
raw = monthly(dP)
R["peaks_unmasked"], smo_u, R["clock_unmasked"] = chronology(raw)
R["peaks_masked"], smo_m, R["clock_masked"] = chronology(mask_covid(raw))
print(R["peaks_unmasked"]); print(R["clock_unmasked"]); print(R["peaks_masked"]); print(R["clock_masked"])
R["monthly_2020"] = {d.strftime("%Y-%m"): round(float(v), 2) for d, v in raw.loc["2020-01":"2020-08"].items()}
pd.DataFrame({"brent_raw": raw, "brent_smoothed_unmasked": smo_u}).to_csv("../outputs/brent_monthly_index.csv", float_format="%.4f")
json.dump(R, open("../outputs/brent_results.json", "w"), indent=1, default=str)

# Figure A3: Brent monthly index (no mask) with WTI smoothed index for comparison
w = pd.read_csv("../outputs/monthly_indexes.csv", index_col=0, parse_dates=True)
yr = lambda idx: idx.year + (idx.month - 0.5) / 12
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(yr(raw.index), raw.values, color=GREY, lw=0.8, label="Brent, monthly mean |daily change| (no mask)")
ax.plot(yr(smo_u.index), smo_u.values, color=DARK, lw=1.8, label="Brent, 6-month centered mean")
wcol = [c for c in w.columns if "6mo" in c]
if wcol: ax.plot(yr(w.index), w[wcol[0]].values, color=TEAL, lw=1.2, ls="--", label="WTI, 6-month centered mean (masked)")
for q in R["peaks_unmasked"]:
    d = pd.Timestamp(q["peak"] + "-01") + pd.offsets.MonthEnd(0); x = yr(pd.DatetimeIndex([d]))[0]
    ax.annotate(q["peak"], (x, smo_u.loc[d]), xytext=(x, raw.loc[d - pd.DateOffset(months=4):d + pd.DateOffset(months=4)].max() + 0.35),
                ha="center", fontsize=8, color=RUST, arrowprops=dict(arrowstyle="-", color=RUST, lw=0.6), bbox=dict(fc="white", ec="none", pad=0.5))
ax.axvline(2000, color=GREY, ls=":", lw=1); ax.set_xlim(1987, 2027); ax.set_ylim(0, 6.6)
ax.set_ylabel(r"\$/bbl per day"); ax.set_xlabel("Year"); ax.legend(frameon=False, fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig("../outputs/FA3_brent_chronology.png", dpi=200); plt.close()
print("done")
