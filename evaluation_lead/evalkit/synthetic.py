"""Synthetic table with exactly the DATA.md schema (used by the tests and the demo; the real
parquet files are never needed to test the harness)."""
import numpy as np
import pandas as pd

from .config import WEATHER_BASE_VARS, WINDOWS


def make_frame(pollutant="NO2", n_stations=6, seed=0, encode_leads=False,
               start="2022-01-01", end="2026-10-31") -> pd.DataFrame:
    """encode_leads=True fills every '<var>_h{k}' column with the constant k, so a test can see
    which lead a model or the harness used."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    D = len(dates)
    rows = []
    doy = dates.dayofyear.to_numpy()
    dow = dates.dayofweek.to_numpy()
    for s in range(n_stations):
        base = 20 + 5 * s
        season = 6 * np.cos(2 * np.pi * (doy - 20) / 365.25)
        weekly = np.where(dow >= 5, -3.0, 1.0)
        latent = np.zeros(D)
        for t in range(1, D):
            latent[t] = 0.7 * latent[t - 1] + rng.normal(0, 3)
        obs = np.maximum(base + season + weekly + latent + rng.normal(0, 1.5, D), -1.0)
        obs[rng.random(D) < 0.03] = np.nan
        wlat = rng.normal(10, 6, D)
        d = {
            "station": f"FR{s:05d}", "date": dates, "pollutant": pollutant, "obs": obs,
            "window": [next((w for w, (lo, hi) in WINDOWS.items() if pd.Timestamp(lo) <= x <= pd.Timestamp(hi)), "x")
                       for x in dates],
            "day_of_week": dow, "month": dates.month, "day_of_year": doy,
            "is_weekend": (dow >= 5).astype(int), "is_holiday": 0,
        }
        for h in range(1, 4):
            cams = obs + rng.normal(0, 2 + h, D)
            cams[rng.random(D) < 0.25] = np.nan
            d[f"cams_h{h}"] = cams
        for h in range(1, 8):
            for v in WEATHER_BASE_VARS:
                d[f"{v}_h{h}"] = float(h) if encode_leads else wlat + rng.normal(0, h, D) + (180 if v == "wd_mean" else 0)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)
