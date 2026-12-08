'''
appendix_e.py: the supporting analyses for Appendix E
--> polluted days, months against CAMS, history length and model size, training overlap, weekends
Needs output/rows.parquet from score_all.py. Run from the repository folder: python significance/appendix_e.py
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / "evaluation_lead"))
from evalkit import load_panels, load_forecasts, score_rows
from evalkit.metrics import common_sample

pd.set_option("display.width", 200)
ai_names = ["chronos2_weather", "t0gamma_weather", "timestral_weather"]
rows = pd.read_parquet(here / "output" / "rows.parquet")


def mae(d, by):
    #Stations first, then over stations (same averaging as the official scores)
    return d.groupby(by + ["station"])["ae"].mean().groupby(by).mean()


#E1. Polluted days, days 1-3, rows where every model and CAMS have a forecast
print("\nE1 polluted days")
c = common_sample(rows[rows["horizon"] <= 3])
daily = {p: pd.read_parquet(root / f"evaluation_lead/data/{f}_daily.parquet", columns=["station", "date", "obs"])
         for p, f in [("NO2", "no2"), ("PM2.5", "pm25")]}
for pol in ("PM2.5", "NO2"):
    d = c[c["pollutant"] == pol]
    thr = d[d["label"] == "cams"]["obs"].quantile(0.9)
    #Share of all stations at or above the threshold on each day --> region-wide if at least 40%
    share = daily[pol].assign(hi=daily[pol]["obs"] >= thr).groupby("date")["hi"].mean()
    top = d[d["obs"] >= thr].copy()
    top["scope"] = np.where(top["target_date"].map(share) >= 0.4, "region-wide", "local")
    out = top.groupby(["scope", "label"])["ae"].mean().unstack("label")
    bias = top.groupby("label")["err"].mean()
    n = top[top["label"] == "cams"].groupby("scope").size()
    days = top[top["label"] == "cams"].groupby("scope")["target_date"].nunique()
    allp = top.groupby("label")["ae"].mean()
    print(pol, "threshold", round(thr, 1), "rows", n.to_dict(), "days", days.to_dict())
    print(pd.concat([out.T, allp.rename("all polluted"), bias.rename("bias")], axis=1).round(2))

#E2. PM2.5 by month, days 1-3, best AI and LightGBM against CAMS
print("\nE2 months")
p = c[c["pollutant"] == "PM2.5"].assign(month=lambda x: x["target_date"].dt.to_period("M").astype(str))
m = mae(p, ["month", "label"]).unstack("label")[["t0gamma_weather", "lightgbm", "cams"]]
m["ratio_ai_cams"] = m["t0gamma_weather"] / m["cams"]
print(m.round(2))

#E3. History length and model size, validation, history-only variant
print("\nE3 history and size")
ai = root / "ai_models" / "forecasts"
files = {}
for mdl in ("chronos2", "t0gamma", "timestral"):
    files[f"{mdl}_full"] = ai / f"{mdl}_zero_shot_validation.parquet"
    for w in ("4w", "13w", "52w"):
        files[f"{mdl}_{w}"] = ai / "explore" / f"{mdl}_zero_shot_{w}_validation.parquet"
files["timestral28m_full"] = ai / "explore" / "timestral28m_zero_shot_validation.parquet"
for mdl in ("chronos2", "t0gamma", "timestral"):
    files[f"{mdl}_weathervalid"] = ai / f"{mdl}_weather_validation.parquet"
panels = load_panels(root / "evaluation_lead/data/no2_daily.parquet", root / "evaluation_lead/data/pm25_daily.parquet")
tables = []
for label, path in files.items():
    f = load_forecasts(str(path))
    f["model"], f["variant"] = label, ""
    tables.append(f)
v = score_rows(pd.concat(tables, ignore_index=True), panels, "validation")
hist = common_sample(v[~v["label"].str.endswith("weathervalid")])
hm = mae(hist, ["label", "pollutant"]).unstack("pollutant")
print(hm.round(2))
for mdl in ("chronos2", "t0gamma", "timestral"):
    for w in ("4w", "13w", "52w"):
        print(mdl, w, (hm.loc[f"{mdl}_{w}"] / hm.loc[f"{mdl}_full"] - 1).mul(100).round(1).to_dict())
print("28M vs 209M", hm.loc[["timestral28m_full", "timestral_full"]].round(2).to_dict())

#E4. Training overlap: gap to Chronos-2 (with weather) on validation and on test
print("\nE4 overlap")
val = common_sample(v[v["label"].str.endswith("weathervalid")])
gv = mae(val, ["label", "pollutant"]).unstack("pollutant")
test = common_sample(rows[rows["label"].isin(ai_names)])
gt = mae(test, ["label", "pollutant"]).unstack("pollutant")
for mdl in ("t0gamma", "timestral"):
    print(mdl, "validation", (gv.loc[f"{mdl}_weathervalid"] / gv.loc["chronos2_weathervalid"] - 1).mul(100).round(1).to_dict(),
          "test", (gt.loc[f"{mdl}_weather"] / gt.loc["chronos2_weather"] - 1).mul(100).round(1).to_dict())
tm = test.assign(month=test["target_date"].dt.to_period("M").astype(str))
mm = mae(tm, ["pollutant", "month", "label"]).unstack("label")
mm = pd.DataFrame({"t0gamma": mm["t0gamma_weather"] / mm["chronos2_weather"],
                   "timestral": mm["timestral_weather"] / mm["chronos2_weather"]}).unstack("pollutant")
print(mm.round(2))

#E5. Weekdays and weekends, NO2, test year
print("\nE5 weekends")
nc = common_sample(rows[rows["label"] != "cams"])
nc = nc[nc["pollutant"] == "NO2"].assign(weekend=lambda x: x["target_date"].dt.dayofweek >= 5)
wk = mae(nc, ["label", "weekend"]).unstack("weekend")
wk["change_%"] = (wk[True] / wk[False] - 1) * 100
print(wk.round(2))
