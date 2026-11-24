"""Reference implementations: they show how a model plugs in, and give the two reference lines
(seasonal naive and CAMS) that every other result is read against."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import CAMS_MAX_HORIZON, DEFAULT_LEVELS, SEASONAL_LAG
from .protocol import Forecaster, ForecastResult, make_origins, qcol


class SeasonalNaive(Forecaster):
    """Forecast for day d+h = value observed 7 days before the target (last week, same weekday).
    If that day is missing, falls back to 14, 21, 28 days before. Quantiles = point + empirical
    quantiles of the lag-7 errors over the last `window` days (same spread for every horizon)."""
    name = "seasonal_naive"

    def __init__(self, levels=DEFAULT_LEVELS, window: int = 365):
        self.levels, self.window = np.asarray(levels, float), window

    def forecast(self, ctx):
        obs, T = ctx.obs, ctx.obs.shape[0]
        S, H = obs.shape[1], len(ctx.horizons)
        point = np.full((S, H), np.nan)
        for j, h in enumerate(ctx.horizons):
            k0 = int(np.ceil(h / SEASONAL_LAG))           # smallest lag multiple that is <= origin
            for k in range(k0, k0 + 4):
                idx = T - 1 + h - SEASONAL_LAG * k
                if idx < 0:
                    break
                v = obs[idx]
                point[:, j] = np.where(np.isnan(point[:, j]), v, point[:, j])
        lo = max(SEASONAL_LAG, T - self.window)
        resid = obs[lo:] - obs[lo - SEASONAL_LAG: T - SEASONAL_LAG]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rq = np.nanquantile(resid, self.levels, axis=0).T   # (S, Q)
        return ForecastResult(self.levels, point[:, :, None] + rq[:, None, :], point)


def cams_forecasts(panel, origins) -> pd.DataFrame:
    """CAMS MOS-optimised forecasts in the common file format (point only, horizons 1-3).
    cams_h{h} on target day D comes from the run issued on D - h, so for origin d it is the
    forecast for d + h made at 00 UTC of day d (it cannot see day d's observations)."""
    out = []
    for o in pd.DatetimeIndex(origins):
        ctx = panel.context(o)
        t = len(ctx.dates) - 1
        for h in ctx.horizons[ctx.horizons <= CAMS_MAX_HORIZON]:
            out.append(pd.DataFrame({
                "model": "cams_mos", "variant": "", "pollutant": panel.pollutant,
                "station": list(panel.stations), "origin": o, "horizon": int(h),
                "target_date": o + pd.Timedelta(days=int(h)), "point": panel.cams[h - 1, t + h],
            }))
    return pd.concat(out, ignore_index=True)


def cams_origins(panel, split, step=3):
    return make_origins(panel, split, step)
