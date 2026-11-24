'''
run_timestral.py: Mistral's Timestral, plugged into evaluation kit
--> python run_timestral.py --variant zero_shot (pollution history only)
--> python run_timestral.py --variant weather (+ weather forecasts and calendar)

Timestral is pre-trained, so nothing to fit
At every forecast date the evaluation kit gives us "ctx" (everything known that day),
we reshape it for Timestral, ask for the next 1-7 days and hand back 21 quantiles for all 84 stations at once
'''

import numpy as np
import torch
from timestral import TimestralForecaster

from shared import history_start, run_from_command_line
from evalkit import Forecaster, ForecastResult

#Same numbers every run
torch.manual_seed(0)
np.random.seed(0)

#Loading the model once, every forecast date reuses
#Pinned to the exact version used for validation (frozen --> same model for the test year)
timestral = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365")


class timestral_model(Forecaster):
    name = "timestral" #Becomes "model" column in the results

    def __init__(self, variant="zero_shot"):
        self.variant = variant #"zero_shot" or "weather"

    #Called once per forecast date d, ctx = everything known at the end of day d
    #Kit stores time first, stations second:
    #--> ctx.obs (days, stations): pollution up to d, NaN = missing day
    #--> ctx.past_weather (days, stations, 11): weather forecasts made 1 day ahead
    #--> ctx.future_weather (h, stations, 11): forecast for d+h, made h days earlier
    #--> ctx.past_calendar, ctx.future_calendar: weekday, holiday ... per day
    #Timestral wants stations first, time last --> we flip the arrays
    def forecast(self, ctx):
        #1. Same history for every run: 14 March 2024 up to day d
        keep = ctx.dates >= history_start

        #2. Pollution history: one row per station, one column per day (missing days stay NaN, Timestral handles them)
        history = ctx.obs[keep].T.astype(np.float32)
        n_stations = history.shape[0]
        n_days_ahead = len(ctx.horizons) #7, fewer at the very end of the data

        if self.variant == "zero_shot":
            result = timestral.forecast(history, prediction_length=n_days_ahead)

        else:
            #3. Weather: past days + forecast days as one timeline
            #Evaluation kit took each future day from the right lead (made h days earlier), we join them
            weather = np.concatenate([ctx.past_weather[keep], ctx.future_weather]) #(timeline, stations, 11)
            weather = weather.transpose(1, 2, 0) #(stations, 11, timeline)

            #4. Calendar for the same timeline, identical for every station: repeated once per station
            calendar = np.concatenate([ctx.past_calendar[keep], ctx.future_calendar])
            column = list(ctx.calendar_names)
            timeline = len(calendar)
            holiday = calendar[:, column.index("is_holiday")].astype(np.float32) #1 on public holidays
            weekday = calendar[:, column.index("day_of_week")].astype(np.int64) #0 = Monday
            holiday = np.broadcast_to(holiday, (n_stations, 1, timeline))
            weekday = np.broadcast_to(weekday, (n_stations, 1, timeline)).copy()

            #5. Inputs known for the forecast days too: 11 weather forecasts + holiday flag (0/1: Timestral reads it as on/off)
            #Weekday goes in separately as a category, not a number
            known_inputs = np.concatenate([weather, holiday], axis=1).astype(np.float32)
            result = timestral.forecast(history, prediction_length=n_days_ahead, known_covariates=known_inputs, categorical_known_covariates=weekday)

        #6. Handing back all 21 levels (0.01 ... 0.99), incl. the five Evaluation step needs (0.1, 0.25, 0.5, 0.75, 0.9)
        #Median = point forecast
        levels = np.array([float(x) for x in result.quantile_levels])
        quantiles = np.asarray(result.quantiles)[:, 0, :, :] #(stations, 1, days ahead, 21) --> drop the 1
        return ForecastResult(levels, quantiles)

if __name__ == "__main__":
    run_from_command_line(timestral_model)
