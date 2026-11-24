'''
run_t0gamma.py: The Forecasting Company's t0-gamma, plugged into Majorie's evaluation kit (only if time)

Install once: pip install "tfc-t0[torch]>=0.6.0"  (older versions run t0-gamma wrongly without an error)

Run from the ai_models folder:
--> python run_t0gamma.py --variant zero_shot (pollution history only)
--> python run_t0gamma.py --variant weather (+ weather forecasts and calendar)
--> Saves forecasts/t0gamma_<variant>_validation.parquet
--> No --split test before Majorie's go

Same array shapes as Timestral. Differences:
--> No category inputs --> weekday goes in as six 0/1 columns (mon ... sat)
--> Default settings only: its published scores use four extra options, we leave them off (say so in the note)
'''

import numpy as np
import torch
from t0 import T0Forecaster

from shared import history_start, run_from_command_line   #shared first: it tells Python where evalkit is
from evalkit import DEFAULT_LEVELS, Forecaster, ForecastResult

#Same numbers every run
torch.manual_seed(0)
np.random.seed(0)

#Loading the model once
#Pinned to the exact version used for validation (frozen --> same model for the test year)
t0gamma = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma", revision="fef67abad3eed4f227c7b536a6e8ee4e9ab1080d").eval()

#Quantile levels we ask for: 0.05, 0.10 ... 0.95 (Majorie's default set, incl. the five she needs)
levels = [float(x) for x in DEFAULT_LEVELS]


class t0gamma_model(Forecaster):
    name = "t0gamma"     #Becomes the "model" column in the results

    def __init__(self, variant="zero_shot"):
        self.variant = variant     #"zero_shot" or "weather"

    #Called once per forecast date d, ctx = everything known at the end of day d (same ctx as Timestral)
    def forecast(self, ctx):
        #1. Same history for every run: 14 March 2024 up to day d
        keep = ctx.dates >= history_start

        #2. Pollution history: one row per station, one column per day (NaN = missing, t0 handles it)
        history = ctx.obs[keep].T.astype(np.float32)          #(stations, days)
        n_stations = history.shape[0]
        n_days_ahead = len(ctx.horizons)

        if self.variant == "zero_shot":
            result = t0gamma.predict(history, horizon=n_days_ahead, quantile_levels=levels)

        else:
            #3. Weather: past days + forecast days as one timeline, flipped to stations first
            weather = np.concatenate([ctx.past_weather[keep], ctx.future_weather])   #(timeline, stations, 11)
            weather = weather.transpose(1, 2, 0)                                     #(stations, 11, timeline)

            #4. Calendar on the same timeline: holiday flag + weekday as six 0/1 columns (sunday = all zeros)
            calendar = np.concatenate([ctx.past_calendar[keep], ctx.future_calendar])
            column = list(ctx.calendar_names)
            weekday = calendar[:, column.index("day_of_week")].astype(int)
            calendar_rows = [calendar[:, column.index("is_holiday")]] + [(weekday == day).astype(float) for day in range(6)]
            calendar_rows = np.broadcast_to(np.stack(calendar_rows), (n_stations, 7, len(calendar)))

            #5. Inputs known for the forecast days too: 11 weather + 7 calendar columns
            known_inputs = np.concatenate([weather, calendar_rows], axis=1).astype(np.float32)
            result = t0gamma.predict(history, horizon=n_days_ahead, quantile_levels=levels,
                                     future_covariates=known_inputs)

        #6. Quantiles come back as (stations, days ahead, levels), already in the kit's shape
        quantiles = np.asarray(result.quantiles)
        return ForecastResult(np.array(levels), quantiles)


if __name__ == "__main__":
    run_from_command_line(t0gamma_model)
