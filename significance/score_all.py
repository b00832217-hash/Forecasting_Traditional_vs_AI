'''
score_all.py: score every test-year forecast file the same way as the official evaluation (evalkit)
--> one table of scored rows (output/rows.parquet), used by tests.py
--> prints the numbers in the report: Table 1, Table 2, Appendix B and Appendix D

Run from the repository folder: python significance/score_all.py
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / "evaluation_lead"))
from evalkit import load_panels, load_forecasts, score_rows, make_origins, SeasonalNaive, run_backtest
from evalkit.baselines import cams_forecasts
from evalkit.metrics import common_sample

ai_folder = root / "ai_models" / "forecasts"
trad_folder = root / "traditional_models" / "forecasts"
output = here / "output"
output.mkdir(exist_ok=True)

files = {
    "chronos2_weather": ai_folder / "chronos2_weather_test.parquet",
    "t0gamma_weather": ai_folder / "t0gamma_weather_test.parquet",
    "timestral_weather": ai_folder / "timestral_weather_test.parquet",
    "chronos2_history": ai_folder / "chronos2_zero_shot_test.parquet",
    "t0gamma_history": ai_folder / "t0gamma_zero_shot_test.parquet",
    "timestral_history": ai_folder / "timestral_zero_shot_test.parquet",
    "sarimax": trad_folder / "sarimax_test.parquet",
    "lightgbm": trad_folder / "lightgbm_weather_test.parquet",
}

panels = load_panels(root / "evaluation_lead/data/no2_daily.parquet", root / "evaluation_lead/data/pm25_daily.parquet")

#Forecast files, one label per model and variant
tables = []
for label, path in files.items():
    fc = load_forecasts(str(path))
    fc["model"], fc["variant"] = label, ""
    tables.append(fc)

#Reference lines: seasonal naive (deterministic, same code as the official runs) and CAMS (days 1-3)
for pollutant, panel in panels.items():
    naive = run_backtest(SeasonalNaive(), panel, "test", step=3, final=True, log_path=str(output / "naive_rebuild.log"))
    naive["model"], naive["variant"] = "naive", ""
    tables.append(naive)
    cams = cams_forecasts(panel, make_origins(panel, "test", 3))
    cams["model"], cams["variant"] = "cams", ""
    tables.append(cams)

rows = score_rows(pd.concat(tables, ignore_index=True), panels, "test")
keep = ["label", "pollutant", "station", "origin", "horizon", "target_date", "obs", "point", "ae", "err", "pin_avg", "cover80"]
rows[keep].to_parquet(output / "rows.parquet")


def mae(d, by):
    '''Average over days within each station first, then over stations (official averaging)'''
    return d.groupby(by + ["station"])["ae"].mean().groupby(by).mean()


def station_mean(d, col, by):
    return d.groupby(by + ["station"])[col].mean().groupby(by).mean()


pd.set_option("display.width", 200)
same = common_sample(rows[rows["label"] != "cams"])     #same rows for every model, CAMS left out

#Table 1: MAE and relative MAE (geometric mean over stations of MAE / naive MAE)
st = same.groupby(["pollutant", "station", "label"])["ae"].mean().unstack("label")
relative = np.exp(np.log(st.div(st["naive"], axis=0)).groupby(level="pollutant").mean()).T
print("Table 1: MAE\n", mae(same, ["label", "pollutant"]).unstack().round(2))
print("Table 1: relative MAE\n", relative.round(2))

#Table 2: MAE by day ahead
print("Table 2: MAE by day ahead\n", mae(same, ["label", "pollutant", "horizon"]).unstack("horizon").round(2))

#Appendix B: bias and coverage of the 80% range, overall and by day
print("Appendix B: bias\n", station_mean(same, "err", ["label", "pollutant"]).unstack().round(2))
print("Appendix B: inside 80% range\n", station_mean(same, "cover80", ["label", "pollutant"]).unstack().round(2))
print("Appendix B: inside 80% range by day\n",
      station_mean(same, "cover80", ["label", "pollutant", "horizon"]).unstack("horizon")[[1, 3, 7]].round(2))

#Appendix D: days 1-3, rows where CAMS and every model have a forecast
with_cams = common_sample(rows[rows["horizon"] <= 3])
print("Appendix D: MAE with CAMS\n", mae(with_cams, ["label", "pollutant", "horizon"]).unstack("horizon").round(2))
for pollutant in ("NO2", "PM2.5"):
    s = with_cams[with_cams["pollutant"] == pollutant].groupby(["label", "station"])["ae"].mean().unstack("label")
    better = {m: int((s[m] < s["cams"]).sum()) for m in s.columns if m != "cams"}
    print(pollutant, "stations where each model beats CAMS (of", len(s), "):", better)
