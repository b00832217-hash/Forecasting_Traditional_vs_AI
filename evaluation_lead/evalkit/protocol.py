"""The contract every model plugs into, the rolling-origin loop and the forecast-file format.

Forecast file (one row per model x pollutant x station x origin x horizon):
    model, variant, pollutant, station, origin, horizon, target_date, point, q0.05 ... q0.95
`origin` = last observed day d (forecast issued at the end of d), `target_date` = d + horizon.
Quantile columns are named by level (qcol). Point-only models (e.g. CAMS) have no q columns.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import MAX_HORIZON, REQUIRED_LEVELS, WINDOWS, qcol
from .panel import OriginContext, Panel

KEYS = ["label", "pollutant", "station", "origin", "horizon"]
BASE_COLS = ["model", "variant", "pollutant", "station", "origin", "horizon", "target_date", "point"]


@dataclass
class ForecastResult:
    """What forecast() returns. S stations, H = len(ctx.horizons), Q quantile levels."""
    levels: np.ndarray = None                 # (Q,) e.g. [0.05, ..., 0.95]
    quantiles: Optional[np.ndarray] = None    # (S, H, Q)
    point: Optional[np.ndarray] = None        # (S, H); defaults to the 0.5 quantile


class Forecaster:
    """Subclass this. Implement forecast(ctx). `variant` separates runs of one model,
    e.g. 'zero_shot' vs 'weather'. Use ONLY the fields of ctx; never open the data files."""
    name = "model"
    variant = ""

    def forecast(self, ctx: OriginContext) -> ForecastResult:
        raise NotImplementedError


def make_origins(panel: Panel, split: str, step: int = 3) -> pd.DatetimeIndex:
    """Origins whose first target (horizon 1) falls in the split window.
    The first origin is the day before the window starts; the grid then advances `step` days."""
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    lo, hi = (pd.Timestamp(x) for x in WINDOWS[split])
    last = min(hi - pd.Timedelta(days=1), panel.last_date - pd.Timedelta(days=1))
    return pd.date_range(lo - pd.Timedelta(days=1), last, freq=f"{int(step)}D")


def to_frame(name: str, variant: str, ctx: OriginContext, res: ForecastResult) -> pd.DataFrame:
    S, H = len(ctx.stations), len(ctx.horizons)
    point, q = res.point, res.quantiles
    levels = None
    if q is not None:
        q = np.asarray(q, float)
        levels = np.asarray(res.levels, float)
        if q.shape != (S, H, len(levels)):
            raise ValueError(f"quantiles shape {q.shape}, expected {(S, H, len(levels))}")
        order = np.argsort(levels)
        levels, q = levels[order], np.sort(q[..., order], axis=-1)   # monotone, no crossing
        if point is None:
            m = np.isclose(levels, 0.5)
            if not m.any():
                raise ValueError("no point forecast and no 0.5 level to use as one")
            point = q[..., np.argmax(m)]
    if point is None:
        raise ValueError("forecast() must return a point forecast or quantiles")
    point = np.asarray(point, float)
    if point.shape != (S, H):
        raise ValueError(f"point shape {point.shape}, expected {(S, H)}")
    data = {
        "model": name, "variant": variant, "pollutant": ctx.pollutant,
        "station": np.repeat(np.array(ctx.stations), H),
        "origin": ctx.origin,
        "horizon": np.tile(ctx.horizons, S),
        "target_date": np.tile(ctx.future_dates.to_numpy(), S),
        "point": point.reshape(-1),
    }
    if q is not None:
        for i, l in enumerate(levels):
            data[qcol(l)] = q[..., i].reshape(-1)
    return pd.DataFrame(data)


def run_backtest(forecaster: Forecaster, panel: Panel, split: str, step: int = 3,
                 final: bool = False, origins=None, log_path: str = "test_runs.log",
                 progress: bool = False) -> pd.DataFrame:
    """Rolling-origin backtest. At each origin the model sees data up to that day only.

    split='validation' runs on a panel that physically ends on 2025-10-31 (the test year is not
    even in memory). split='test' is locked: it needs final=True and every run is appended to
    `log_path`, so the team can see how many times the test year was used.
    """
    if split == "test":
        if not final:
            raise PermissionError("The test year is locked. Tune on split='validation'; "
                                  "pass final=True only for the agreed final runs.")
        with open(log_path, "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{forecaster.name}\t"
                    f"{forecaster.variant}\t{panel.pollutant}\tstep={step}\n")
    elif split == "validation":
        panel = panel.truncate(WINDOWS["validation"][1])
    else:
        raise ValueError("split must be 'validation' or 'test'")
    origins = make_origins(panel, split, step) if origins is None else pd.DatetimeIndex(origins)
    out = []
    for i, o in enumerate(origins):
        ctx = panel.context(o)
        if len(ctx.horizons) == 0:
            continue
        out.append(to_frame(forecaster.name, forecaster.variant, ctx, forecaster.forecast(ctx)))
        if progress and i % 20 == 0:
            print(f"  {forecaster.name} {panel.pollutant}: origin {o.date()} ({i + 1}/{len(origins)})")
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- files and validation
def level_cols(df: pd.DataFrame) -> list:
    pairs = [(float(m.group(1)), c) for c in df.columns if (m := re.fullmatch(r"q(\d?\.\d+)", c))]
    return [c for _, c in sorted(pairs)]


def levels_of(df: pd.DataFrame) -> list:
    return [float(c[1:]) for c in level_cols(df)]


def label_of(df: pd.DataFrame) -> pd.Series:
    v = df["variant"].fillna("").astype(str)
    return df["model"].astype(str) + np.where(v == "", "", ":" + v)


def validate_forecast_frame(df: pd.DataFrame, allow_point_only: bool = True) -> list:
    """Return a list of problems (empty list = file is acceptable)."""
    bad = [f"missing column '{c}'" for c in BASE_COLS if c not in df.columns]
    if bad:
        return bad
    p = []
    if not df["horizon"].between(1, MAX_HORIZON).all():
        p.append(f"horizon outside 1..{MAX_HORIZON}")
    gap = (pd.to_datetime(df["target_date"]) - pd.to_datetime(df["origin"])).dt.days
    if not (gap == df["horizon"]).all():
        p.append("target_date != origin + horizon for some rows (timing error)")
    tmp = df.assign(label=label_of(df))
    if tmp.duplicated(KEYS).any():
        p.append("duplicate (model, pollutant, station, origin, horizon) rows")
    lv = levels_of(df)
    if lv:
        miss = [l for l in REQUIRED_LEVELS if not any(np.isclose(l, x) for x in lv)]
        if miss:
            p.append(f"required quantile levels missing: {miss}")
        arr = df[level_cols(df)].to_numpy(float)
        if np.isinf(arr).any():
            p.append("infinite quantile values")
        if (np.diff(arr, axis=1) < -1e-9).any():
            p.append("crossing quantiles (not monotone in level)")
    elif not allow_point_only:
        p.append("no quantile columns")
    if np.isinf(df["point"].to_numpy(float)).any():
        p.append("infinite point forecasts")
    return p


def save_forecasts(df: pd.DataFrame, path: str) -> str:
    """Parquet if an engine exists, else gzip CSV. Returns the path written."""
    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        alt = re.sub(r"\.parquet$", "", path) + ".csv.gz"
        df.to_csv(alt, index=False)
        return alt


def load_forecasts(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    for c in ("origin", "target_date"):
        df[c] = pd.to_datetime(df[c])
    return df
