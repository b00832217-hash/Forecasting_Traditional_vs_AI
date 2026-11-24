"""TEMPLATE: copy this file, rename it (e.g. run_timestral.py), replace TemplateModel with your model.

Run from the evaluation_lead folder, with the virtual environment active:
    python templates/run_my_model.py --split validation          # dry run on the validation window
    python templates/run_my_model.py --split test --final        # ONLY when Marjorie says so (logged)

It writes ONE file with both pollutants: forecasts/<model>_<variant>_<split>.parquet
(or .csv.gz if pyarrow is missing) and checks that the file is valid.
"""
import argparse
import os
import sys
import warnings
from math import ceil

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evalkit import (DEFAULT_LEVELS, Forecaster, ForecastResult, load_panels,  # noqa: E402
                     run_backtest, save_forecasts, validate_forecast_frame)

NO2_PATH = "data/no2_daily.parquet"
PM25_PATH = "data/pm25_daily.parquet"


class TemplateModel(Forecaster):
    """Example: quantiles of the same weekday over the last 8 weeks. Replace the body of forecast().

    What forecast() receives (ctx), all for ONE origin day d, all stations at once (S stations):
      ctx.obs              (T, S)    daily means up to and including d; NaN = missing day
      ctx.dates            (T,)      the dates of those rows
      ctx.past_weather     (T, S, V) weather forecast (lead 1) for past days; NaN before 2024-03-14
      ctx.future_weather   (H, S, V) weather forecast for day d+h, already taken from the right lead
      ctx.future_calendar  (H, C)    day_of_week, month, day_of_year, is_weekend, is_holiday of d+h
      ctx.past_calendar    (T, C)    same, for past days
      ctx.weather_names, ctx.calendar_names   column names of the last axis
      ctx.horizons         (H,)      1..7 (fewer for the very last origins: respect it)
      ctx.stations         tuple of S station codes (the order of axis 1 / your output)
    Return ForecastResult(levels, quantiles) with quantiles of shape (S, H, Q), in ug/m3 on the
    RAW scale (if you model log values, back-transform before returning).
    The levels must include 0.1, 0.25, 0.5, 0.75, 0.9. The point forecast is the 0.5 quantile.
    Never read the parquet files or any other data inside forecast(): use ctx only.
    """
    name = "template_weekday"        # short, no spaces: it becomes the model name in all tables
    variant = "zero_shot"            # e.g. "zero_shot" or "weather" (runs with / without covariates)

    def forecast(self, ctx):
        obs = ctx.obs
        T, S = obs.shape
        H = len(ctx.horizons)
        levels = np.array(DEFAULT_LEVELS)
        q = np.full((S, H, len(levels)), np.nan)
        for j, h in enumerate(ctx.horizons):
            target_pos = T - 1 + h                       # row index of day d+h (it is in the future)
            first_k = ceil(h / 7)                        # smallest lag in weeks that is <= d
            idx = [target_pos - 7 * k for k in range(first_k, first_k + 8) if target_pos - 7 * k >= 0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q[:, j, :] = np.nanquantile(obs[idx], levels, axis=0).T
        # Using weather (variant "weather"): ctx.future_weather[j] is (S, V) for horizon ctx.horizons[j].
        # Fill gaps if your model cannot take NaN (e.g. ctx.past_weather is NaN before 2024-03-14).
        return ForecastResult(levels, q)


def run(panels, split, step, final, out_dir="forecasts", model=None):
    model = model or TemplateModel()
    parts = []
    for pollutant, panel in panels.items():
        print(f"{model.name}:{model.variant} {pollutant} {split} ...")
        parts.append(run_backtest(model, panel, split, step=step, final=final,
                                  log_path=os.path.join(out_dir, "test_runs.log"), progress=True))
    fc = pd.concat(parts, ignore_index=True)
    problems = validate_forecast_frame(fc)
    if problems:
        raise SystemExit("INVALID forecast file: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    path = save_forecasts(fc, os.path.join(out_dir, f"{model.name}_{model.variant}_{split}.parquet"))
    print(f"OK: {len(fc):,} rows written to {path}")
    return fc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--step", type=int, default=3, help="days between origins (keep 3 unless told)")
    ap.add_argument("--final", action="store_true", help="required for --split test")
    a = ap.parse_args()
    run(load_panels(NO2_PATH, PM25_PATH), a.split, a.step, a.final)
