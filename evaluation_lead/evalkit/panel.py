"""Panel = one pollutant as dense arrays, and the per-origin view models are allowed to see.

The leakage rule is enforced here, in one place:
  * a model gets an OriginContext that contains observations up to the origin day only;
  * the weather for target day origin+h is read from the "_h{h}" columns (runs made h days
    earlier), never from another lead;
  * CAMS is NOT part of the context. It is a benchmark, not an input.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (CALENDAR_COLS, CAMS_MAX_HORIZON, MAX_HORIZON, SEASONAL_LAG,
                     WEATHER_BASE_VARS, WINDOWS)


@dataclass(frozen=True)
class OriginContext:
    """Everything a model may use at one forecast origin (end of UTC day `origin`)."""
    pollutant: str
    origin: pd.Timestamp
    stations: tuple
    dates: pd.DatetimeIndex          # (T,) all days <= origin
    obs: np.ndarray                  # (T, S) daily means, NaN = missing, last row = origin day
    weather_names: tuple             # (V,)
    past_weather: np.ndarray         # (T, S, V) lead-1 forecasts for past days (NaN before 2024-03-14)
    calendar_names: tuple            # (C,)
    past_calendar: np.ndarray        # (T, C)
    horizons: np.ndarray             # (H,) usually 1..7; shorter near the end of the data
    future_dates: pd.DatetimeIndex   # (H,) origin + h
    future_weather: np.ndarray       # (H, S, V) from the "_h{h}" columns, h = horizon
    future_calendar: np.ndarray      # (H, C)


class Panel:
    """Dense arrays (dates x stations) for one pollutant, built from the DATA.md table."""

    def __init__(self, frame: pd.DataFrame, wind_as_sincos: bool = True):
        df = frame.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        self.pollutant = str(df["pollutant"].iloc[0])
        self.dates = pd.DatetimeIndex(sorted(df["date"].unique()))
        self.stations = tuple(sorted(df["station"].unique()))
        D, S = len(self.dates), len(self.stations)
        grid = pd.MultiIndex.from_product([self.dates, self.stations], names=["date", "station"])
        d = df.set_index(["date", "station"]).reindex(grid)

        def col(name):
            if name not in d.columns:
                raise KeyError(f"column '{name}' missing from the {self.pollutant} table")
            return d[name].to_numpy(float).reshape(D, S)

        self.obs = col("obs")
        base = [v for v in WEATHER_BASE_VARS if v != "wd_mean"]
        names = list(base) + (["wd_sin", "wd_cos"] if wind_as_sincos else ["wd_mean"])
        self.weather_names = tuple(names)
        wx = np.full((MAX_HORIZON, D, S, len(names)), np.nan, dtype=np.float32)
        for h in range(1, MAX_HORIZON + 1):
            for i, v in enumerate(base):
                wx[h - 1, :, :, i] = col(f"{v}_h{h}")
            wd = col(f"wd_mean_h{h}")
            if wind_as_sincos:   # wind direction is circular: 359 deg and 1 deg are neighbours
                wx[h - 1, :, :, len(base)] = np.sin(np.deg2rad(wd))
                wx[h - 1, :, :, len(base) + 1] = np.cos(np.deg2rad(wd))
            else:
                wx[h - 1, :, :, len(base)] = wd
        self.weather = wx
        self.cams = np.stack([
            col(f"cams_h{h}") if f"cams_h{h}" in d.columns else np.full((D, S), np.nan)
            for h in range(1, CAMS_MAX_HORIZON + 1)
        ])                                                         # (3, D, S), MOS-optimised CAMS
        cal = df.groupby("date")[list(CALENDAR_COLS)].first().reindex(self.dates)
        self.calendar_names = tuple(CALENDAR_COLS)
        self.calendar = cal.to_numpy(float)                        # (D, C)
        for a in (self.obs, self.weather, self.cams, self.calendar):
            a.setflags(write=False)

    # ------------------------------------------------------------------ helpers
    @property
    def last_date(self) -> pd.Timestamp:
        return self.dates[-1]

    def truncate(self, end) -> "Panel":
        """Panel that physically contains no day after `end` (use it to tune without the test year)."""
        end = pd.Timestamp(end)
        n = int((self.dates <= end).sum())
        p = copy.copy(self)
        p.dates = self.dates[:n]
        p.obs, p.weather, p.cams, p.calendar = (
            self.obs[:n], self.weather[:, :n], self.cams[:, :n], self.calendar[:n])
        return p

    def subset(self, stations) -> "Panel":
        idx = [self.stations.index(s) for s in stations]
        p = copy.copy(self)
        p.stations = tuple(stations)
        p.obs, p.weather, p.cams = self.obs[:, idx], self.weather[:, :, idx], self.cams[:, :, idx]
        return p

    def window_of(self, date) -> str:
        date = pd.Timestamp(date)
        for w, (lo, hi) in WINDOWS.items():
            if pd.Timestamp(lo) <= date <= pd.Timestamp(hi):
                return w
        return "outside"

    def obs_long(self) -> pd.DataFrame:
        return pd.DataFrame({
            "station": np.tile(np.array(self.stations), len(self.dates)),
            "target_date": np.repeat(self.dates.to_numpy(), len(self.stations)),
            "obs": self.obs.reshape(-1),
        })

    def history_scale(self) -> pd.Series:
        """MASE scale per station: mean |y_t - y_{t-7}| over days of the HISTORY window only."""
        lo, hi = (pd.Timestamp(x) for x in WINDOWS["history"])
        idx = np.where((self.dates >= lo) & (self.dates <= hi))[0]
        idx = idx[idx >= SEASONAL_LAG]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                s = np.nanmean(np.abs(self.obs[idx] - self.obs[idx - SEASONAL_LAG]), axis=0)
        return pd.Series(s, index=list(self.stations), name="scale")

    # ------------------------------------------------------------------ the leakage gate
    def context(self, origin) -> OriginContext:
        origin = pd.Timestamp(origin)
        t = self.dates.get_loc(origin)
        H = int(min(MAX_HORIZON, len(self.dates) - 1 - t))
        hs = np.arange(1, H + 1)
        S, V = len(self.stations), len(self.weather_names)
        fw = (np.stack([self.weather[h - 1, t + h] for h in hs])
              if H > 0 else np.empty((0, S, V), np.float32))
        return OriginContext(
            pollutant=self.pollutant, origin=origin, stations=self.stations,
            dates=self.dates[: t + 1], obs=self.obs[: t + 1],
            weather_names=self.weather_names, past_weather=self.weather[0, : t + 1],
            calendar_names=self.calendar_names, past_calendar=self.calendar[: t + 1],
            horizons=hs, future_dates=self.dates[t + 1: t + 1 + H],
            future_weather=fw, future_calendar=self.calendar[t + 1: t + 1 + H],
        )


def load_panels(no2_path, pm25_path, **kw) -> dict:
    """Read the two Data-lead files. Needs pyarrow (or fastparquet) installed."""
    return {"NO2": Panel(pd.read_parquet(no2_path), **kw),
            "PM2.5": Panel(pd.read_parquet(pm25_path), **kw)}
