import pandas as pd
from evalkit import load_panels, SeasonalNaive
from evalkit.leakage import run_all_checks

NO2 = "data/no2_daily.parquet"
PM25 = "data/pm25_daily.parquet"

f = pd.read_parquet(NO2)
print(f.shape)                      # expected: (148260, 90)
print(f["window"].value_counts())

panels = load_panels(NO2, PM25)
run_all_checks(lambda p: SeasonalNaive(), f, panels["NO2"])
print("leakage checks OK")
