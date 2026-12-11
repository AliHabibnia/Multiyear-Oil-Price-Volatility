"""Brent frequency spectra, companions to Figures 4 and 6. Run from the code/ folder: python brent_spectra.py
Uses the same functions, settings and seeds as brent_check.py; the first three nominal runs reproduce Table A1 exactly.
Brent is shown without the COVID mask (it never traded below zero). Adds inflation-adjusted, level-normalized and
percentage variants (GARCH 500 replicates, as for WTI Table 3).
Writes outputs/brent_spectra_results.json, outputs/brent_spectra.csv, outputs/FA1_brent_prepost.png, outputs/FA2_brent_variants.png."""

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


# ---------------- variants (same definitions as analysis_main.py) ----------------
cpi = pd.read_csv("../data/cpi_monthly_FRED_CPIAUCSL.csv", parse_dates=["observation_date"]).set_index("observation_date").iloc[:, 0]
real = p * (cpi.iloc[-1] / cpi.reindex(p.index, method="ffill").ffill())
dR = real.diff().abs().dropna()
lvl = p.rolling(252 * 5, center=True, min_periods=252).mean()
dN = (p.diff().abs() / lvl).dropna()
SERIES = {"nominal": dP, "real": dR, "normalized": dN, "pct": r.abs()}
LABEL = {"nominal": "Nominal $ (author's index)", "real": "Inflation-adjusted $ (2026)",
         "normalized": "$ change / 5-yr avg price", "pct": "Percentage change |log return|"}

def runk(kind, a, b, covid, garch_n=NREP, shuffle=True):
    m = monthly(sl(SERIES[kind], a, b).dropna())
    if covid: m = mask_covid(m)
    x = m.values; frac, peak = band_stat(x)
    ar, a1 = null_ar1(x); g, specs, gp = null_garch(a, b, kind, covid, garch_n, keep_spec=True)
    out = dict(index=kind, period=f"{a[:4]}-{b[:4]}", covid_masked=covid, dominant_period_yr=round(float(peak), 2),
               band_peak_yr=round(band_peak(x), 2), band_share=round(float(frac), 3), p_ar1=round(pval(ar, frac), 3),
               ar1=round(float(a1), 2), p_garch=round(pval(g, frac), 3), garch_band_share_95=round(float(np.quantile(g, 0.95)), 3))
    if shuffle: out["p_shuffle"] = round(pval(null_shuffle(SERIES[kind], a, b, covid), frac), 3)
    return out, dict(x=x, specs=specs)

A0, A1, B1 = "1987-06-01", "2000-01-01", "2026-09-30"
# Same order and replicate counts as brent_check.py, so these three rows reproduce Table A1 exactly.
post, post_d = runk("nominal", A1, B1, False)
postm, postm_d = runk("nominal", A1, B1, True)
pre, pre_d = runk("nominal", A0, "1999-12-31", False)
var, var_d = [], {}
for k in ["real", "normalized", "pct"]:
    for (a, b) in [(A0, "1999-12-31"), (A1, B1)]:
        o, d = runk(k, a, b, False, garch_n=500, shuffle=False); var.append(o); var_d[(k, o["period"])] = d
var_d[("nominal", "2000-2026")] = post_d
R = dict(nominal=[post, postm, pre], variants=var)
print(pd.DataFrame(R["nominal"]).to_string()); print(pd.DataFrame(var).to_string())
json.dump(R, open("../outputs/brent_spectra_results.json", "w"), indent=1)
pub = json.load(open("../outputs/brent_results.json"))["main"]
for a_, b_ in zip([post, postm, pre], pub[:3]):
    for key in ["dominant_period_yr", "band_share", "p_shuffle", "p_ar1", "p_garch"]:
        assert a_[key] == b_[key], (key, a_[key], b_[key])
print("Nominal rows match brent_results.json exactly.")

def curve(d):
    f_, P_ = spectrum(d["x"]); pr = 1 / f_; s_ = (pr >= 1) & (pr <= 12)
    return pr[s_], P_[s_], np.quantile(d["specs"], 0.95, axis=0)[s_]
sp = {}
for nm, d in [("1987-1999_nominal", pre_d), ("2000-2026_nominal", post_d), ("2000-2026_nominal_masked", postm_d)] + \
             [(f"2000-2026_{k}", var_d[(k, "2000-2026")]) for k in ["real", "normalized", "pct"]]:
    pr, P_, e_ = curve(d); sp["period_yr"] = pr; sp[nm + "_power"] = P_; sp[nm + "_garch95_power"] = e_
pd.DataFrame(sp).to_csv("../outputs/brent_spectra.csv", index=False, float_format="%.6f")

def panel(a_, d, title):
    pr, P_, e_ = curve(d)
    a_.axvspan(3, 4.5, color=GOLD, alpha=0.12); a_.plot(pr, P_, color=TEAL, lw=2); a_.plot(pr, e_, color=GREY, ls=":", lw=1.2)
    a_.set_xscale("log"); a_.set_xticks([1, 2, 3, 4, 6, 8, 12]); a_.set_xticklabels([1, 2, 3, 4, 6, 8, 12]); a_.minorticks_off()
    a_.set_title(title, fontsize=9.5, fontweight="normal")
# Figure A1: Brent pre vs post (companion to Figure 4)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
for a_, (nm, d, o) in zip(axs, [("1987-1999", pre_d, pre), ("2000-2026 (no mask)", post_d, post)]):
    panel(a_, d, f"{nm}: dominant {o['dominant_period_yr']} yr, 3-4.5 yr peak {o['band_peak_yr']} yr\nS = {o['band_share']:.3f}, GARCH p = {o['p_garch']:.3f}"); a_.set_xlabel("Period (years)")
axs[0].set_ylabel("Power (normalized)")
plt.tight_layout(); plt.savefig("../outputs/FA1_brent_prepost.png", dpi=200); plt.close()
# Figure A2: Brent index variants (companion to Figure 6)
allo = {("nominal", "2000-2026"): post, **{(v["index"], v["period"]): v for v in var}}
fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True)
for a_, k in zip(axs.flat, ["nominal", "real", "normalized", "pct"]):
    o = allo[(k, "2000-2026")]; panel(a_, var_d[(k, "2000-2026")], f"{LABEL[k]}\ndominant {o['dominant_period_yr']} yr, 3-4.5 yr peak {o['band_peak_yr']} yr, GARCH p = {o['p_garch']:.3f}")
for a_ in axs[1]: a_.set_xlabel("Period (years)")
for a_ in axs[:, 0]: a_.set_ylabel("Power (normalized)")
plt.tight_layout(); plt.savefig("../outputs/FA2_brent_variants.png", dpi=200); plt.close()
print("done")
