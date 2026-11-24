'''
run_chronos.py: Amazon's Chronos-2, plugged into Majorie's evaluation kit

Run from the ai_models folder:
--> python run_chronos.py --variant zero_shot (pollution history only)
--> python run_chronos.py --variant weather (+ weather forecasts and calendar)
--> Saves forecasts/chronos2_<variant>_validation.parquet
--> No --split test before Majorie's go

Same idea as Timestral: pre-trained, nothing to fit. Difference: Chronos-2 takes a table
(one row per station and day) instead of arrays, so we build that table from ctx.
Released Oct 2025, before the test year --> our "clean" comparison for Timestral.
'''

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

from shared import history_start, run_from_command_line   #shared first: it tells Python where evalkit is
from evalkit import DEFAULT_LEVELS, Forecaster, ForecastResult

#Same numbers every run
torch.manual_seed(0)
np.random.seed(0)

#Loading the model once, on the CPU
#Pinned to the exact version used for validation (frozen --> same model for the test year)
chronos = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", revision="29ec3766d36d6f73f0696f85560a422f50e8498c")

#Quantile levels we ask for: 0.05, 0.10 ... 0.95 (Majorie's default set, incl. the five she needs)
levels = [float(x) for x in DEFAULT_LEVELS]
weekday_names = np.array(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])


class chronos_model(Forecaster):
    name = "chronos2"     #Becomes the "model" column in the results

    def __init__(self, variant="zero_shot"):
        self.variant = variant     #"zero_shot" or "weather"

    #Called once per forecast date d, ctx = everything known at the end of day d (same ctx as Timestral)
    #Chronos-2 wants a long table: station | date | obs | (inputs), one row per station and day
    def forecast(self, ctx):
        #1. Same history for every run: 14 March 2024 up to day d
        keep = ctx.dates >= history_start
        past_dates = ctx.dates[keep]
        stations = list(ctx.stations)
        n_days_ahead = len(ctx.horizons)

        #2. Pollution history as a long table (missing days stay NaN, Chronos-2 handles them)
        history = ctx.obs[keep]                                       #(days, stations)
        past = pd.DataFrame({
            "station": np.tile(stations, len(past_dates)),
            "date": np.repeat(past_dates, len(stations)),
            "obs": history.ravel(),
        })

        if self.variant == "zero_shot":
            future = None

        else:
            #3. Same rows for the forecast days, without obs (that's what we forecast)
            future = pd.DataFrame({
                "station": np.tile(stations, n_days_ahead),
                "date": np.repeat(ctx.future_dates, len(stations)),
            })

            #4. Weather: one column per variable, past values in "past", forecast values in "future"
            #Kit already took each future day from the right lead (made h days earlier)
            for i, variable in enumerate(ctx.weather_names):
                past[variable] = ctx.past_weather[keep][:, :, i].ravel()
                future[variable] = ctx.future_weather[:, :, i].ravel()

            #5. Calendar: holiday flag (0/1) + weekday as a category ("mon", "tue" ...)
            column = list(ctx.calendar_names)
            past_calendar, future_calendar = ctx.past_calendar[keep], ctx.future_calendar
            past["holiday"] = np.repeat(past_calendar[:, column.index("is_holiday")], len(stations)).astype(float)
            future["holiday"] = np.repeat(future_calendar[:, column.index("is_holiday")], len(stations)).astype(float)
            past["weekday"] = np.repeat(weekday_names[past_calendar[:, column.index("day_of_week")].astype(int)], len(stations))
            future["weekday"] = np.repeat(weekday_names[future_calendar[:, column.index("day_of_week")].astype(int)], len(stations))
            #Columns present in both tables = inputs known for the forecast days too

        #6. Forecast all stations in one call (each station on its own, no learning across stations)
        result = chronos.predict_df(past, future_df=future, prediction_length=n_days_ahead,
                                    quantile_levels=levels, id_column="station",
                                    timestamp_column="date", target="obs")

        #7. Back from a long table to (stations, days ahead, levels), in the kit's station order
        #Chronos-2 names each quantile column by its level, e.g. "0.1"
        result["date"] = pd.to_datetime(result["date"])
        result = result.set_index(["station", "date"])
        order = pd.MultiIndex.from_product([stations, ctx.future_dates])
        quantiles = np.stack([result[str(level)].reindex(order).to_numpy().reshape(len(stations), n_days_ahead)
                              for level in levels], axis=-1)
        #Median = point forecast ("predictions" in Chronos-2's table is the mean, not used)
        return ForecastResult(np.array(levels), quantiles)


if __name__ == "__main__":
    run_from_command_line(chronos_model)
