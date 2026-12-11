"""Final figures F1, F8 and F9 (run after analysis_main.py)."""
import numpy as np, pandas as pd, json, glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TEAL, RUST, DARK, GREY = "#20808D", "#A84B2F", "#1B474D", "#9A9A94"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":11,"axes.titleweight":"bold"})
R=json.load(open("../outputs/results.json"))
df=pd.read_csv("../data/wti_daily_FRED_DCOILWTICO.csv",parse_dates=["observation_date"]); df.columns=["date","p"]; df["p"]=pd.to_numeric(df["p"],errors="coerce")
p=df.dropna().set_index("date")["p"].loc[:"2026-09-30"]; dP=p.diff().abs().dropna()
raw=dP.resample("ME").mean(); full=raw.copy(); full.loc["2020-03":"2020-06"]=np.nan; full=full.interpolate()
smo=full.rolling(6,center=True,min_periods=3).mean()
yr=lambda i: i.year+(i.month-0.5)/12
fig,ax=plt.subplots(figsize=(10,4.2))
ax.plot(yr(raw.index),raw.values,color=GREY,lw=0.8,label="Monthly mean |daily change|, raw")
ax.plot(yr(full.index),full.values,color=TEAL,lw=1.0,alpha=0.8,label="March-June 2020 interpolated")
ax.plot(yr(smo.index),smo.values,color=DARK,lw=1.8,label="6-month centered mean")
for q in R["peaks"]:
    if q["peak"]<"2000": continue
    d=pd.Timestamp(q["peak"]+"-01")+pd.offsets.MonthEnd(0); x=yr(pd.DatetimeIndex([d]))[0]; yv=full.loc[d-pd.DateOffset(months=4):d+pd.DateOffset(months=4)].max()
    ax.annotate(q["peak"],(x,smo.loc[d]),xytext=(x,yv+0.45),ha="center",fontsize=8,color=RUST,arrowprops=dict(arrowstyle="-",color=RUST,lw=0.6),bbox=dict(fc="white",ec="none",pad=0.5))
ax.set_ylim(0,6.2); ax.set_xlim(1986,2027); ax.set_ylabel("$/bbl per day"); ax.axvline(2000,color=GREY,ls=":",lw=1)
ax.set_title("F1. WTI first-derivative index: bursts since 2000, roughly every 3.7 years")
ax.legend(frameon=False,fontsize=8,loc="upper left"); ax.text(2018.6,5.95,"raw Apr 2020 off scale",fontsize=7.5,color=GREY,ha="right")
plt.tight_layout(); plt.savefig("../outputs/F1_index.png",dpi=200); plt.close()
import os
OPT="../data/optional/"
if os.path.exists(OPT+"brent_daily.csv") and os.path.exists(OPT+"ovx_daily.csv"):
    def ld(pat):
        s=pd.read_csv(pat,parse_dates=["date"]).set_index("date")["close"].sort_index(); return s[~s.index.duplicated()]
    br=ld(OPT+"brent_daily.csv"); ov=ld(OPT+"ovx_daily.csv")
    fig,axs=plt.subplots(2,2,figsize=(11,5.4),sharex="col",gridspec_kw={"height_ratios":[1,1]})
    for j,(a,b,evs,ttl) in enumerate([("2021-09-01","2022-05-31",[("2021-10-15","Buildup resumes"),("2021-11-29","Index upturn"),("2022-02-24","Invasion")],"Ukraine 2021-22"),
                                       ("2025-11-01","2026-06-30",[("2026-01-02","OVX turns up"),("2026-02-28","US-Israel strikes")],"Iran 2026")]):
        axs[0,j].plot(br.loc[a:b].index,br.loc[a:b].values,color=DARK,lw=1.4); axs[0,j].set_ylabel("Brent $/bbl"); axs[0,j].set_title(ttl)
        axs[1,j].plot(ov.loc[a:b].index,ov.loc[a:b].values,color=RUST,lw=1.3); axs[1,j].set_ylabel("OVX")
        for i,(d,lab) in enumerate(evs):
            for r_ in (0,1): axs[r_,j].axvline(pd.Timestamp(d),color=GREY,ls="--",lw=1)
            axs[1,j].text(pd.Timestamp(d),axs[1,j].get_ylim()[1]*(0.97-0.1*i)," "+lab,fontsize=8,va="top",bbox=dict(fc="white",ec="none",pad=0.3))
        axs[1,j].tick_params(axis="x",rotation=30)
    fig.suptitle("F8. In both wars, volatility was already rising before the first shot",fontweight="bold",fontsize=11)
    plt.tight_layout(); plt.savefig("../outputs/F8_events.png",dpi=200); plt.close()
else:
    print("F8 skipped: run fetch_event_data.py first (optional; F8 appears only in the general article, not in the preprint).")

post=[q for q in R["peaks"] if q["peak"]>="2000"]
yrs=np.array([int(q["peak"][:4])+(int(q["peak"][5:])-0.5)/12 for q in post]); k=np.arange(len(yrs)); c=np.polyfit(k,yrs,1); C=R["clock"]; nxt=C["next_peak"]
fig,ax=plt.subplots(figsize=(8,4))
ax.plot(k,yrs,"o",color=TEAL,ms=7,label="Observed peaks"); kk=np.arange(0,len(yrs)+1); ax.plot(kk,np.polyval(c,kk),color=GREY,lw=1,label=f"Fit: {c[0]:.2f} yr per cycle")
ax.errorbar([len(yrs)],[nxt],yerr=[[nxt-C["pi68"][0]],[C["pi68"][1]-nxt]],fmt="D",color=RUST,capsize=5,label="Projected next peak (68% interval)")
for i,q in enumerate(post): ax.annotate(q["peak"],(i,yrs[i]),xytext=(8,-4),textcoords="offset points",fontsize=8)
ax.annotate("late 2029\n(Apr 2029 to Aug 2030)",(len(yrs),nxt),xytext=(-130,4),textcoords="offset points",fontsize=8,color=RUST)
ax.set_ylim(1998,2034); ax.set_xlabel("Burst number since 2000"); ax.set_ylabel("Year of peak"); ax.legend(frameon=False,fontsize=8,loc="upper left")
ax.set_title("F9. A steady clock: burst peaks fall on a straight line"); plt.tight_layout(); plt.savefig("../outputs/F9_clock.png",dpi=200); plt.close()

# ---------- Preprint Figure 1: daily price, daily first derivative, monthly index (three panels, no title) ----------
fig, ax = plt.subplots(3, 1, figsize=(10, 8.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1.25]})
dy = p.index.year + (p.index.dayofyear - 0.5) / 365.25
ax[0].plot(dy, p.values, color=DARK, lw=0.6); ax[0].axhline(0, color=GREY, lw=0.6)
ax[0].set_ylabel("WTI spot ($/bbl)"); ax[0].set_ylim(-45, 160)
ax[0].annotate("-\\$36.98, 20 Apr 2020", (2020.3, -36.98), xytext=(2010.5, -30), fontsize=8, color=RUST, arrowprops=dict(arrowstyle="-", color=RUST, lw=0.6))
ax[0].text(0.005, 0.95, "a  Daily price", transform=ax[0].transAxes, fontsize=9.5, fontweight="bold", va="top")
ddy = dP.index.year + (dP.index.dayofyear - 0.5) / 365.25
ax[1].plot(ddy, dP.values, color=TEAL, lw=0.45); ax[1].set_ylim(0, 20); ax[1].set_ylabel("|daily change| ($/bbl)")
ax[1].annotate("20-21 Apr 2020: \\$55.29 and \\$45.89 (off scale)", (2020.3, 20), xytext=(2003.0, 17.6), fontsize=8, color=RUST, arrowprops=dict(arrowstyle="-", color=RUST, lw=0.6))
ax[1].text(0.005, 0.95, "b  Daily first derivative, |P(d) - P(d-1)|", transform=ax[1].transAxes, fontsize=9.5, fontweight="bold", va="top")
ax[2].plot(yr(raw.index), raw.values, color=GREY, lw=0.8, label="Monthly mean |daily change|, raw")
ax[2].plot(yr(full.index), full.values, color=TEAL, lw=1.0, alpha=0.8, label="March-June 2020 interpolated")
ax[2].plot(yr(smo.index), smo.values, color=DARK, lw=1.8, label="6-month centered mean")
for q in R["peaks"]:
    if q["peak"] < "2000": continue
    d = pd.Timestamp(q["peak"] + "-01") + pd.offsets.MonthEnd(0); x = yr(pd.DatetimeIndex([d]))[0]; yv = full.loc[d - pd.DateOffset(months=4):d + pd.DateOffset(months=4)].max()
    ax[2].annotate(q["peak"], (x, smo.loc[d]), xytext=(x, yv + 0.45), ha="center", fontsize=8, color=RUST, arrowprops=dict(arrowstyle="-", color=RUST, lw=0.6), bbox=dict(fc="white", ec="none", pad=0.5))
ax[2].set_ylim(0, 6.2); ax[2].set_ylabel("$/bbl per day"); ax[2].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.9))
ax[2].text(0.005, 0.98, "c  Monthly index", transform=ax[2].transAxes, fontsize=9.5, fontweight="bold", va="top")
ax[2].text(2018.6, 5.95, "raw Apr 2020 off scale", fontsize=7.5, color=GREY, ha="right")
for a_ in ax: a_.axvline(2000, color=GREY, ls=":", lw=1); a_.set_xlim(1986, 2027)
ax[2].set_xlabel("Year"); plt.tight_layout(); plt.savefig("../outputs/F1_preprint.png", dpi=200); plt.close()
