"""Replication script. Run from the code/ folder: python analysis_main.py && python figures.py
Consolidated analysis: WTI first-derivative volatility rhythm, 1986-2026.
Produces outputs/results.json, intermediate CSVs and figures F2-F7. figures.py then draws F1, F9 and (optionally) F8."""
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
df = pd.read_csv("../data/wti_daily_FRED_DCOILWTICO.csv", parse_dates=["observation_date"]); df.columns = ["date", "p"]
df["p"] = pd.to_numeric(df["p"], errors="coerce"); p = df.dropna().set_index("date")["p"].loc[:"2026-09-30"]
cpi = pd.read_csv("../data/cpi_monthly_FRED_CPIAUCSL.csv", parse_dates=["observation_date"]).set_index("observation_date").iloc[:, 0]
cpi_d = cpi.reindex(p.index, method="ffill").ffill()
real = p * (cpi.iloc[-1] / cpi_d)
ok = (p > 0) & (p.shift() > 0)
r = np.log(p.where(p > 0)).diff().where(ok).dropna()
dP = p.diff().abs().dropna()
dR = real.diff().abs().dropna()
lvl = p.rolling(252 * 5, center=True, min_periods=252).mean()
dN = (p.diff().abs() / lvl).dropna()
R["data"] = dict(start=str(p.index[0].date()), end=str(p.index[-1].date()), n_days=int(len(p)),
                 min_price=float(p.min()), min_date=str(p.idxmin().date()),
                 cpi_last=str(cpi.index[-1].date()))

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

SERIES = {"nominal": dP, "real": dR, "normalized": dN, "pct": r.abs()}
LABEL = {"nominal": "Nominal $ (author's index)", "real": "Inflation-adjusted $ (2026)",
         "normalized": "$ change / 5-yr avg price", "pct": "Percentage change |log return|"}

def run(kind, a, b, covid, garch_n=NREP, keep_spec=False, shuffle=True):
    m = monthly(sl(SERIES[kind], a, b).dropna())
    if covid: m = mask_covid(m)
    x = m.values; frac, peak = band_stat(x)
    ar, a1 = null_ar1(x)
    g, specs, gp = null_garch(a, b, kind, covid, garch_n, keep_spec)
    out = dict(index=kind, period=f"{a[:4]}-{b[:4]}", covid_masked=covid, dominant_period_yr=round(float(peak), 2),
               band_share=round(float(frac), 3), p_ar1=round(pval(ar, frac), 3), ar1=round(float(a1), 2),
               p_garch=round(pval(g, frac), 3), garch_band_share_95=round(float(np.quantile(g, 0.95)), 3))
    if shuffle:
        sh = null_shuffle(SERIES[kind], a, b, covid)
        out["p_shuffle"] = round(pval(sh, frac), 3)
    return out, dict(x=x, ar=ar, g=g, sh=(sh if shuffle else None), specs=specs, m=m)

A0, A1, B1 = "1986-01-01", "2000-01-01", "2026-09-30"
# --- main: nominal 2000-2026 masked and unmasked
main_m, main_d = run("nominal", A1, B1, True, keep_spec=True)
main_u, main_ud = run("nominal", A1, B1, False, keep_spec=True)
pre, pre_d = run("nominal", A0, "1999-12-31", False, keep_spec=True)
sub, sub_d = run("nominal", A1, "2019-12-31", False, garch_n=500)
R["main"] = [main_m, main_u, pre, sub]
print(pd.DataFrame(R["main"]).to_string())

# --- index variants
var = []
var_d = {}
for k in ["nominal", "real", "normalized", "pct"]:
    for (a, b, cv) in [(A0, "1999-12-31", False), (A1, B1, True), (A1, "2019-12-31", False)]:
        if k == "nominal" and (a, b, cv) == (A1, B1, True): o, d = main_m, main_d
        elif k == "nominal" and a == A0: o, d = pre, pre_d
        elif k == "nominal" and b == "2019-12-31": o, d = sub, sub_d
        else: o, d = run(k, a, b, cv, garch_n=500, keep_spec=(b == B1), shuffle=False)
        var.append(o); var_d[(k, o["period"])] = d
R["variants"] = var
print(pd.DataFrame(var).to_string())

# --- robustness (nominal, AR1 + GARCH 300)
rob = []
for s in ["1996-01-01", "1998-01-01", "2000-01-01", "2002-01-01", "2004-01-01"]:
    o, _ = run("nominal", s, B1, True, garch_n=300, shuffle=False); o["test"] = f"Start {s[:4]}"; rob.append(o)
for (ma, mb) in [("2020-04", "2020-04"), ("2020-03", "2020-05"), ("2020-03", "2020-06"), ("2020-02", "2020-07")]:
    m = mask_covid(monthly(sl(dP, A1, B1)), ma, mb); fr, pk = band_stat(m.values); ar, _ = null_ar1(m.values)
    rob.append(dict(test=f"Mask {ma} to {mb}", dominant_period_yr=round(float(pk), 2), band_share=round(float(fr), 3), p_ar1=round(pval(ar, fr), 3)))
m = monthly(sl(dP, A1, B1)); wz = sl(dP, A1, B1).clip(upper=sl(dP, A1, B1).quantile(0.995))
fr, pk = band_stat(monthly(wz).values); ar, _ = null_ar1(monthly(wz).values)
rob.append(dict(test="Winsorize daily at 99.5th pct (no mask)", dominant_period_yr=round(float(pk), 2), band_share=round(float(fr), 3), p_ar1=round(pval(ar, fr), 3)))
xm = main_d["x"]
for bd in [(2.5, 5.0), (3.0, 4.0), (3.0, 4.5), (3.5, 4.5)]:
    BAND = bd; fr, pk = band_stat(xm); ar, _ = null_ar1(xm); g = main_d["g"]
    rob.append(dict(test=f"Band {bd[0]}-{bd[1]} yr", dominant_period_yr=round(float(pk), 2), band_share=round(float(fr), 3), p_ar1=round(pval(ar, fr), 3)))
BAND = (3.0, 4.5)
R["robust"] = rob
print(pd.DataFrame(rob).to_string())

# --- peaks, intervals, onsets, clock
full = mask_covid(monthly(dP))
smo = full.rolling(6, center=True, min_periods=3).mean()
pk_i, _ = find_peaks(smo.values, distance=24, prominence=smo.std() * 0.5)
pk_dates = smo.index[pk_i]
base = full.rolling(24, min_periods=12).median().shift(1)
peaks = []
for d in pk_dates:
    w = full.loc[d - pd.DateOffset(months=18):d]; bb = base.loc[w.index]; on = w[w > 1.5 * bb]
    peaks.append(dict(peak=d.strftime("%Y-%m"), level=round(float(smo.loc[d]), 2),
                      onset=(on.index[0].strftime("%Y-%m") if len(on) else ""),
                      lead_months=(int((d.year - on.index[0].year) * 12 + d.month - on.index[0].month) if len(on) else None)))
post = [q for q in peaks if q["peak"] >= "2000"]
yrs = np.array([int(q["peak"][:4]) + (int(q["peak"][5:]) - 0.5) / 12 for q in post])
iv = np.diff(yrs)
for q, v in zip(post[1:], iv): q["interval_yr"] = round(float(v), 2)
k = np.arange(len(yrs)); c = np.polyfit(k, yrs, 1); res_ = yrs - np.polyval(c, k); sd = res_.std(ddof=2)
nxt = np.polyval(c, len(yrs))
# prediction interval incl. parameter uncertainty
X = np.c_[np.ones(len(k)), k]; cov = sd**2 * np.linalg.inv(X.T @ X); x0 = np.array([1, len(yrs)])
se_pred = np.sqrt(sd**2 + x0 @ cov @ x0)
R["peaks"] = peaks
R["clock"] = dict(period=round(float(c[0]), 2), resid_sd_yr=round(float(sd), 2), next_peak=round(float(nxt), 2),
                  pi68=[round(float(nxt - se_pred), 2), round(float(nxt + se_pred), 2)],
                  pi95=[round(float(nxt - 2.45 * se_pred), 2), round(float(nxt + 2.45 * se_pred), 2)],
                  mean_interval=round(float(iv.mean()), 2), sd_interval=round(float(iv.std(ddof=1)), 2),
                  median_lead_months=float(np.median([q["lead_months"] for q in post if q["lead_months"] is not None])))
print(peaks); print(R["clock"])
# 2021 monthly index detail
R["idx2021"] = {d.strftime("%Y-%m"): round(float(v), 2) for d, v in monthly(dP).loc["2021-01":"2022-06"].items()}

# ---------------- wavelet ----------------
def wavelet(m):
    x = detrend(m.values); x = (x - x.mean()) / x.std(); N = len(x); dt = 1 / 12
    w0 = 6; s0 = 2 * dt; dj = 1 / 12; J = int(np.log2(N * dt / s0) / dj)
    scales = s0 * 2 ** (np.arange(J + 1) * dj); fourier = 4 * np.pi / (w0 + np.sqrt(2 + w0**2)); periods = scales * fourier
    pad = int(2 ** np.ceil(np.log2(N))) * 2; X = np.fft.fft(np.r_[x, np.zeros(pad - N)]); kk = 2 * np.pi * np.fft.fftfreq(pad, dt)
    W = np.array([np.fft.ifft(X * np.sqrt(2 * np.pi * s / dt) * np.pi**-0.25 * np.exp(-(s * kk - w0) ** 2 / 2) * (kk > 0))[:N] for s in scales])
    power = np.abs(W) ** 2; a1 = np.corrcoef(x[:-1], x[1:])[0, 1]; freq = dt / periods
    Pk = (1 - a1**2) / (1 + a1**2 - 2 * a1 * np.cos(2 * np.pi * freq)); sig95 = (Pk * chi2.ppf(0.95, 2) / 2)[:, None]
    coi = fourier / np.sqrt(2) * dt * np.r_[np.arange(1, (N + 1) // 2 + 1), np.arange(N // 2, 0, -1)][:N]
    sel = (periods >= BAND[0]) & (periods <= BAND[1]); Cd = 0.776
    bavg = dj * dt / Cd * np.sum(power[sel] / scales[sel, None], axis=0)
    Savg = 1 / np.sum(1 / scales[sel]); na = sel.sum(); Pavg = Savg * np.sum(Pk[sel] / scales[sel])
    Smid = np.sqrt(scales[sel][0] * scales[sel][-1])  # geometric midpoint of the band scales (Torrence and Compo eq. 28)
    dof = 2 * na * Savg / Smid * np.sqrt(1 + (na * dj / 0.6) ** 2); sigb = dj * dt / Cd / Savg * Pavg * chi2.ppf(0.95, dof) / dof
    return dict(power=power, periods=periods, sig95=sig95, coi=coi, bavg=bavg, sigb=sigb, a1=a1)
def wsummary(w, idx):
    s = pd.Series(w["bavg"] > w["sigb"], index=idx); cok = pd.Series(w["coi"] >= 3.75, index=idx)
    runs = []; cur = None; prev = None
    for d, v in s.items():
        if v and cur is None: cur = d
        if not v and cur is not None: runs.append(f"{cur:%Y-%m} to {prev:%Y-%m}"); cur = None
        prev = d
    if cur is not None: runs.append(f"{cur:%Y-%m} to {prev:%Y-%m}")
    pct = {f"{a}-{b}": round(100 * float((s.loc[a:b] & cok.loc[a:b]).sum() / max(cok.loc[a:b].sum(), 1)), 1) for a, b in [("1986", "1999"), ("2000", "2026")]}
    return dict(sig_runs=runs, pct_months_sig_inside_coi=pct, sig_level=round(float(w["sigb"]), 3), ar1=round(float(w["a1"]), 2))
WV = {}
for kname in ["nominal", "normalized", "pct"]:
    mm = mask_covid(monthly(SERIES[kname].dropna()).loc[:"2026-09"])
    WV[kname] = (wavelet(mm), mm.index)
R["wavelet"] = {k: wsummary(*WV[k]) for k in WV}
print(R["wavelet"])

# ---------------- figures ----------------
def yr(idx): return idx.year + (idx.month - 0.5) / 12
# F1
fig, ax = plt.subplots(figsize=(10, 3.8))
raw = monthly(dP)
ax.plot(yr(raw.index), raw.values, color=GREY, lw=0.8, label="Monthly mean |daily change|, raw")
ax.plot(yr(full.index), full.values, color=TEAL, lw=1.1, label="March-June 2020 interpolated")
ax.plot(yr(smo.index), smo.values, color=DARK, lw=1.8, label="6-month centered mean")
for q in post:
    d = pd.Timestamp(q["peak"] + "-15"); ax.annotate(q["peak"], (yr(pd.DatetimeIndex([d]))[0], smo.loc[d.to_period('M').to_timestamp('M')]),
                xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8, color=RUST)
ax.set_ylim(0, 5.5); ax.set_xlim(1986, 2026.8); ax.set_ylabel("$/bbl per day")
ax.axvline(2000, color=GREY, ls=":", lw=1)
ax.set_title("F1. WTI first-derivative index: bursts since 2000, roughly every 3.7 years")
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.text(2020.3, 5.25, "Raw April 2020 off scale", fontsize=7.5, color=GREY, ha="center")
plt.tight_layout(); plt.savefig("../outputs/F1_index.png", dpi=200); plt.close()
# F2
f, Pm = spectrum(main_d["x"]); _, Pu = spectrum(main_ud["x"]); per = 1 / f
env = np.quantile(main_d["specs"], 0.95, axis=0)
fig, ax = plt.subplots(figsize=(10, 4))
sel = (per >= 1) & (per <= 14)
ax.axvspan(3, 4.5, color=GOLD, alpha=0.12, label="3-4.5 yr band")
ax.plot(per[sel], Pm[sel], color=TEAL, lw=2, label="COVID months masked")
ax.plot(per[sel], Pu[sel], color=RUST, lw=1.3, ls="--", label="COVID left in")
ax.plot(per[sel], env[sel], color=GREY, lw=1, ls=":", label="95th pct of 1,000 GARCH histories")
ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 4, 6, 8, 12]); ax.set_xticklabels([1, 2, 3, 4, 6, 8, 12])
ax.set_xlabel("Period (years)"); ax.set_ylabel("Power (normalized)")
ax.set_title(f"F2. 2000-2026 spectrum: dominant period {main_m['dominant_period_yr']} yr once the COVID anomaly is masked")
ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.savefig("../outputs/F2_spectrum.png", dpi=200); plt.close()
# F3 null distributions
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=False)
obs = main_m["band_share"]
for a_, (nm, arr, pv) in zip(axs, [("Shuffled days (author's original control)", main_d["sh"], main_m["p_shuffle"]),
                                    ("AR(1) red noise", main_d["ar"], main_m["p_ar1"]),
                                    ("GARCH(1,1) volatility clustering", main_d["g"], main_m["p_garch"])]):
    a_.hist(arr, bins=40, color=GREY, alpha=0.8); a_.axvline(obs, color=RUST, lw=2)
    a_.set_title(nm, fontsize=9); a_.set_xlabel("Share of power in 3-4.5 yr band"); a_.text(obs, a_.get_ylim()[1] * 0.9, f"  observed\n  p = {pv}", color=RUST, fontsize=8)
axs[0].set_ylabel("Simulated histories")
fig.suptitle("F3. The 2000-2026 rhythm against three null models (1,000 simulations each)", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.savefig("../outputs/F3_nulls.png", dpi=200); plt.close()
# F4 pre vs post
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
for a_, (nm, d, o) in zip(axs, [("1986-1999", pre_d, pre), ("2000-2026 (COVID masked)", main_d, main_m)]):
    f_, P_ = spectrum(d["x"]); pr = 1 / f_; s_ = (pr >= 1) & (pr <= 12); e_ = np.quantile(d["specs"], 0.95, axis=0)
    a_.axvspan(3, 4.5, color=GOLD, alpha=0.12); a_.plot(pr[s_], P_[s_], color=TEAL, lw=2); a_.plot(pr[s_], e_[s_], color=GREY, ls=":", lw=1)
    a_.set_xscale("log"); a_.set_xticks([1, 2, 3, 4, 6, 8, 12]); a_.set_xticklabels([1, 2, 3, 4, 6, 8, 12])
    a_.set_title(f"{nm}: peak {o['dominant_period_yr']} yr, GARCH p = {o['p_garch']}", fontsize=9.5); a_.set_xlabel("Period (years)")
axs[0].set_ylabel("Power (normalized)")
fig.suptitle("F4. Control: no 3-4 year rhythm before 2000 (dotted = GARCH 95th percentile)", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.savefig("../outputs/F4_prepost.png", dpi=200); plt.close()
# F5 wavelet nominal (log2 viridis presentation adapted from a blind GPT 6.1 Sol reimplementation; computation unchanged)
w, idx = WV["nominal"]; years = yr(idx)
fig = plt.figure(figsize=(10, 6.8))
gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], width_ratios=[1, 0.022], hspace=0.08, wspace=0.03)
ax = [fig.add_subplot(gs[0, 0])]; ax.append(fig.add_subplot(gs[1, 0], sharex=ax[0])); cax = fig.add_subplot(gs[0, 1])
lp = np.log2(w["power"]); vlo, vhi = -8, float(lp.max()); lv = np.linspace(vlo, vhi, 49)
cf = ax[0].contourf(years, np.log2(w["periods"]), np.clip(lp, vlo, None), levels=lv, cmap="viridis")
ax[0].contour(years, np.log2(w["periods"]), w["power"] / w["sig95"], levels=[1], colors="w", linewidths=1.3)
ax[0].fill_between(years, np.log2(w["coi"]), np.log2(w["periods"].max()), facecolor="white", alpha=0.35,
                   hatch="///", edgecolor="#3A3A3A", linewidth=0)
for b_ in BAND: ax[0].axhline(np.log2(b_), color="white", ls="--", lw=0.8, alpha=0.8)
yt = [0.5, 1, 2, 3, 4, 6, 8, 16]; ax[0].set_yticks(np.log2(yt)); ax[0].set_yticklabels([str(v) for v in yt]); ax[0].set_ylim(np.log2(16), np.log2(0.5))
ax[0].set_ylabel("Period (years)"); plt.setp(ax[0].get_xticklabels(), visible=False)
cb = fig.colorbar(cf, cax=cax, ticks=range(vlo, int(vhi) + 1, 2)); cb.set_label("log\u2082 wavelet power")
for kname, col, lab in [("nominal", RUST, "Nominal $ (author's index)"), ("normalized", TEAL, "$ change / 5-yr avg price"), ("pct", GREY, "Percentage change")]:
    wk, ik = WV[kname]; ax[1].plot(yr(ik), wk["bavg"] / wk["sigb"], color=col, lw=1.6, label=lab)
ax[1].axhline(1, color="k", ls="--", lw=1); ax[1].text(2000.6, 0.86, "95% red-noise threshold", fontsize=8, va="top")
ax[1].set_ylabel("3-4.5 yr band power\n(ratio to threshold)"); ax[1].legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
ax[1].set_ylim(0, 2.6)
for a_ in ax: a_.axvline(2000, color="#D9D9D9" if a_ is ax[0] else GREY, ls=":", lw=1.2)
ax[0].set_xlim(years.min(), years.max()); ax[1].set_xlabel("Year")
plt.savefig("../outputs/F5_wavelet.png", dpi=200, bbox_inches="tight"); plt.close()
# F6 variants
fig, axs = plt.subplots(2, 2, figsize=(10.5, 6), sharex=True)
for a_, kname in zip(axs.flat, ["nominal", "real", "normalized", "pct"]):
    d = var_d[(kname, "2000-2026")]; o = [v for v in var if v["index"] == kname and v["period"] == "2000-2026"][0]
    f_, P_ = spectrum(d["x"]); pr = 1 / f_; s_ = (pr >= 1) & (pr <= 12); e_ = np.quantile(d["specs"], 0.95, axis=0)
    a_.axvspan(3, 4.5, color=GOLD, alpha=0.12); a_.plot(pr[s_], P_[s_], color=TEAL, lw=2); a_.plot(pr[s_], e_[s_], color=GREY, ls=":")
    a_.set_xscale("log"); a_.set_xticks([1, 2, 3, 4, 6, 8, 12]); a_.set_xticklabels([1, 2, 3, 4, 6, 8, 12])
    a_.set_title(f"{LABEL[kname]}\npeak {o['dominant_period_yr']} yr, GARCH p = {o['p_garch']}", fontsize=9)
for a_ in axs[1]: a_.set_xlabel("Period (years)")
fig.suptitle("F6. Four versions of the index, 2000-2026 (COVID masked)", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.savefig("../outputs/F6_variants.png", dpi=200); plt.close()
# F7 robustness start year
st = [q for q in rob if q["test"].startswith("Start")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
xs = [int(q["test"][-4:]) for q in st]
ax[0].plot(xs, [q["dominant_period_yr"] for q in st], "o-", color=TEAL); ax[0].set_ylim(0, 8); ax[0].set_ylabel("Dominant period (yr)"); ax[0].set_xlabel("Start year (end Sep 2026)")
ax[1].plot(xs, [q["p_garch"] for q in st], "o-", color=RUST, label="GARCH"); ax[1].plot(xs, [q["p_ar1"] for q in st], "s--", color=GREY, label="AR(1)")
ax[1].axhline(0.05, color="k", ls=":", lw=1); ax[1].set_ylabel("p-value"); ax[1].set_xlabel("Start year"); ax[1].legend(frameon=False, fontsize=8)
fig.suptitle("F7. Robustness to start date", fontweight="bold", fontsize=11); plt.tight_layout(); plt.savefig("../outputs/F7_robust.png", dpi=200); plt.close()
# event values cited in the general articles (not used in any statistical test); see data/event_values_cited.csv
ev = pd.read_csv("../data/event_values_cited.csv")
R["events"] = {k: (float(v) if not k.endswith("_date") else v) for k, v in zip(ev.key, ev.value)}
R["events"]["ovx_2026_max_date"] = str(ev.loc[ev.key == "ovx_2026_max", "date"].iloc[0])
json.dump(R, open("../outputs/results.json", "w"), indent=1, default=str)
# ---------------- intermediate outputs ----------------
O = "../outputs/"
idx = pd.DataFrame({k + "_raw": monthly(SERIES[k].dropna()) for k in SERIES})
for k in SERIES: idx[k + "_covid_masked"] = mask_covid(monthly(SERIES[k].dropna()))
idx["nominal_masked_6mo_centered_mean"] = smo
idx.index = idx.index.strftime("%Y-%m"); idx.index.name = "month"; idx.to_csv(O + "monthly_indexes.csv")
nl = {}
for nm, dd in [("2000-2026_masked", main_d), ("2000-2026_unmasked", main_ud), ("1986-1999", pre_d), ("2000-2019", sub_d)]:
    for t in ["sh", "ar", "g"]:
        if dd[t] is not None: nl[f"{nm}_{ {'sh':'shuffle','ar':'ar1','g':'garch'}[t]}"] = pd.Series(dd[t])
pd.DataFrame(nl).to_csv(O + "null_band_shares.csv", index_label="replicate")
sp = {}
for nm, dd in [("2000-2026_masked", main_d), ("2000-2026_unmasked", main_ud), ("1986-1999", pre_d)]:
    f_, P_ = spectrum(dd["x"]); sp["period_yr"] = 1 / f_; sp[nm + "_power"] = P_
    sp[nm + "_garch95_power"] = np.quantile(dd["specs"], 0.95, axis=0)
spd = pd.DataFrame(sp); spd[(spd.period_yr >= 1) & (spd.period_yr <= 12)].to_csv(O + "spectra.csv", index=False)
wb = pd.DataFrame({k + "_band_power_over_95pct_threshold": WV[k][0]["bavg"] / WV[k][0]["sigb"] for k in WV}, index=WV["nominal"][1].strftime("%Y-%m"))
wb.index.name = "month"; wb.to_csv(O + "wavelet_band_power.csv")
print("done")
