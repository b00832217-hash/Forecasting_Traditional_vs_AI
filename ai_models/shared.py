'''
shared.py: What every AI model uses

Every run_<model>.py file imports this file, so Timestral, Chronos-2 and t0-gamma are run exactly the same way
--> same data, same forecast dates, same output file
--> Only the model itself differs between files
'''

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#Where things live within the folder
this_folder = Path(__file__).resolve().parent
evaluation_folder = this_folder.parent / "evaluation_lead"
sys.path.insert(0, str(evaluation_folder))

from evalkit import Forecaster, ForecastResult, load_panels, run_backtest, save_forecasts, validate_forecast_frame

#Data files
no2_file = evaluation_folder / "data" / "no2_daily.parquet"
pm25_file = evaluation_folder / "data" / "pm25_daily.parquet"

#Saving a file per run
forecasts_folder = this_folder / "forecasts"

#Rule for every model:
#The weather archive starts on 14 March 2024. Every model and both variants (with and without weather) only see history from this date
history_start = pd.Timestamp("2024-03-14")

#Loading data from pollutants "NO2", "PM2.5"
def load_data():
    return load_panels(no2_file, pm25_file)

#Running one model over every forecast date of a period for poth pollutants, saving one file
#Testing on every third day
def run(model, split="validation", final=False):
    forecasts_folder.mkdir(exist_ok=True)

    tables = []
    for pollutant, data in load_data().items():
        print(f"{model.name} ({model.variant}), {pollutant}, {split}")
        table = run_backtest(model, data, split, step=3, final=final, log_path=str(forecasts_folder / "test_runs.log"), progress=True)
        tables.append(table)
    forecasts = pd.concat(tables, ignore_index=True)

    #Checker: right dates, no duplicates, quantiles in order, the five required levels present
    #If anything is wrong we stop here
    problems = validate_forecast_frame(forecasts)
    if problems:
        raise SystemExit("invalid forecast file: " + "; ".join(problems))

    file_name = f"{model.name}_{model.variant}_{split}.parquet"
    saved_as = save_forecasts(forecasts, str(forecasts_folder / file_name))
    print(f"OK: {len(forecasts):,} rows saved to {saved_as}")

#Log version of any model, for the raw vs log check (proposal 3.10: switch to log only if MAE improves by more than 2%)
#Negative days set to 0, model sees log(1 + x), forecasts turned back into ug/m3 --> files always on the raw scale
#Variant gets "_log" added --> e.g. timestral_zero_shot_log_validation.parquet, never confused with the files for Majorie
class log_version(Forecaster):
    def __init__(self, model):
        self.model = model
        self.name = model.name
        self.variant = model.variant + "_log"

    def forecast(self, ctx):
        log_obs = np.log1p(np.clip(ctx.obs, 0, None))
        result = self.model.forecast(dataclasses.replace(ctx, obs=log_obs))
        return ForecastResult(result.levels, np.expm1(result.quantiles))

#Reading the options typed after the file name
#--variant zero_shot: validation run (default)
#--variant weather: validation run with weather
#--variant weather --split test --final (only after evaluation)
def run_from_command_line(model_class):
    options = argparse.ArgumentParser()
    options.add_argument("--variant", default="zero_shot", choices=["zero_shot", "weather"])
    options.add_argument("--split", default="validation", choices=["validation", "test"])
    options.add_argument("--final", action="store_true")
    options.add_argument("--log", action="store_true")     #raw vs log check only
    chosen = options.parse_args()

    model = model_class(chosen.variant)
    if chosen.log:
        model = log_version(model)
    run(model, chosen.split, final=chosen.final)