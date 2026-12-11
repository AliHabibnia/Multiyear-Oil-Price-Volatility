"""Optional. Downloads the two daily series used only for figure F8 (event timing in the
general article "The Clock Under the Headlines"). Not needed for the preprint.
They are not redistributed in this package because they are third-party licensed data.
- OVX: Cboe Crude Oil Volatility Index, FRED series OVXCLS (identical to the values used).
- Brent: FRED series DCOILBRENTEU (Europe Brent spot, EIA). The published F8 used ICE Brent
  front-month futures settlements, so this line differs slightly; timing is unchanged."""
import os, pandas as pd
os.makedirs("../data/optional", exist_ok=True)
for sid, out in [("OVXCLS", "ovx_daily.csv"), ("DCOILBRENTEU", "brent_daily.csv")]:
    s = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", parse_dates=["observation_date"])
    s.columns = ["date", "close"]; s["close"] = pd.to_numeric(s["close"], errors="coerce")
    s = s.dropna(); s = s[(s.date >= "2018-06-01") & (s.date <= "2026-10-02")]
    s.to_csv("../data/optional/" + out, index=False); print(sid, len(s), "rows ->", out)
