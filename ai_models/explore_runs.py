'''
explore_runs.py: Extra validation runs to understand the models (not for Majorie)

Two questions from the exploration plan (documentation doc):
--> How much history do they need? zero_shot with only the last 4, 13 or 52 weeks, all three models
--> What do 7x more parameters buy? Timestral-28M vs 209M, zero_shot

Validation only, files go to forecasts/explore/ --> never mixed with the files for Majorie
The official run files are only imported, never changed

python explore_runs.py history   (9 runs, about 12 min)
python explore_runs.py size      (1 run, about 1 min)
Then: explore.ipynb, section 9
'''

import argparse
import dataclasses
import importlib

import pandas as pd

from shared import forecasts_folder, load_data
from evalkit import Forecaster, run_backtest, save_forecasts, validate_forecast_frame

explore_folder = forecasts_folder / "explore"

#Which file holds which model class
model_files = {"timestral": ("run_timestral", "timestral_model"),
               "chronos2": ("run_chronos", "chronos_model"),
               "t0gamma": ("run_t0gamma", "t0gamma_model")}

#Same model, but it only sees the last few weeks of history
#Every array of the past is cut the same way --> dates, pollution, weather and calendar stay aligned
class short_history(Forecaster):
    def __init__(self, model, weeks):
        self.model = model
        self.name = model.name
        self.variant = f"{model.variant}_{weeks}w"     #e.g. zero_shot_4w
        self.days = weeks * 7

    def forecast(self, ctx):
        last = slice(-self.days, None)
        shorter = dataclasses.replace(ctx, dates=ctx.dates[last], obs=ctx.obs[last],
                                      past_weather=ctx.past_weather[last], past_calendar=ctx.past_calendar[last])
        return self.model.forecast(shorter)

#Same steps as shared.run, but validation only and saved in forecasts/explore/
def run(model):
    explore_folder.mkdir(parents=True, exist_ok=True)

    tables = []
    for pollutant, data in load_data().items():
        print(f"{model.name} ({model.variant}), {pollutant}, validation")
        tables.append(run_backtest(model, data, "validation", step=3, progress=True))
    forecasts = pd.concat(tables, ignore_index=True)

    problems = validate_forecast_frame(forecasts)
    if problems:
        raise SystemExit("invalid forecast file: " + "; ".join(problems))

    saved_as = save_forecasts(forecasts, str(explore_folder / f"{model.name}_{model.variant}_validation.parquet"))
    print(f"OK: {len(forecasts):,} rows saved to {saved_as}")

#Loading a model class only when needed (importing a run file loads its model)
def model_class(name):
    file_name, class_name = model_files[name]
    return getattr(importlib.import_module(file_name), class_name)

#History length: every model x every length
def history_runs(names, weeks_list):
    for name in names:
        for weeks in weeks_list:
            run(short_history(model_class(name)("zero_shot"), weeks))

#Model size: Timestral-28M with exactly the same code as 209M, only the weights swapped
def size_run():
    import run_timestral
    from timestral import TimestralForecaster
    #Pinned to the version used for the exploration run (downloaded 21 Nov 2026)
    run_timestral.timestral = TimestralForecaster.from_pretrained("mistralai/Timestral-28M", revision="49b26409ac87b5935539a5d8ffe7f397b720db47")
    model = run_timestral.timestral_model("zero_shot")
    model.name = "timestral28m"
    run(model)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("question", choices=["history", "size"])
    options.add_argument("--models", nargs="*", default=list(model_files))
    options.add_argument("--weeks", nargs="*", type=int, default=[4, 13, 52])
    chosen = options.parse_args()

    if chosen.question == "history":
        history_runs(chosen.models, chosen.weeks)
    else:
        size_run()
