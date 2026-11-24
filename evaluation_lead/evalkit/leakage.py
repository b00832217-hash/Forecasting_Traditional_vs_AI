"""Leakage controls from section 5 of the proposal, as functions that raise on failure.
Run them on the REAL data once (run_all_checks) and on every new model before its final run."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .config import MAX_HORIZON, WEATHER_BASE_VARS, WINDOWS
from .panel import Panel
from .protocol import Forecaster, validate_forecast_frame


class LeakageError(AssertionError):
    pass


def _poison_future_obs(frame: pd.DataFrame, origin, seed: int = 0) -> pd.DataFrame:
    """Copy of the table where every observation AFTER `origin` is replaced by garbage."""
    rng = np.random.default_rng(seed)
    f = frame.copy()
    f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    m = f["date"] > pd.Timestamp(origin)
    f.loc[m, "obs"] = rng.uniform(500, 1000, int(m.sum()))
    return f


def check_no_peeking(make_forecaster: Callable[[Panel], Forecaster], frame: pd.DataFrame,
                     origins, **panel_kw) -> None:
    """Same model, same origin, two worlds: the real data and data where all observations after
    the origin are garbage. A model that only uses information up to the origin must give
    identical forecasts. `make_forecaster(panel)` builds a fresh model on the given panel
    (models that keep a reference to the data are caught too). Seed stochastic models inside."""
    for o in pd.DatetimeIndex(origins):
        pa = Panel(frame, **panel_kw)
        pb = Panel(_poison_future_obs(frame, o), **panel_kw)
        ra = make_forecaster(pa).forecast(pa.context(o))
        rb = make_forecaster(pb).forecast(pb.context(o))
        for name in ("point", "quantiles"):
            a, b = getattr(ra, name), getattr(rb, name)
            if a is None and b is None:
                continue
            if not np.allclose(a, b, equal_nan=True):
                raise LeakageError(f"forecast at origin {pd.Timestamp(o).date()} changes when future "
                                   f"observations change ({name}): the model peeks into the future")


def check_horizon_alignment(frame: pd.DataFrame, panel: Panel, origins) -> None:
    """For sampled origins, future weather in the context must equal the raw column '<var>_h{h}'
    of the table at row (origin + h), and the past weather the '_h1' column. Re-derived with a
    plain .loc lookup, independent of the Panel code."""
    f = frame.copy()
    f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    f = f.set_index(["station", "date"]).sort_index()
    st = panel.stations
    for o in pd.DatetimeIndex(origins):
        ctx = panel.context(o)
        for j, h in enumerate(ctx.horizons):
            tgt = o + pd.Timedelta(days=int(h))
            for s_i in (0, len(st) // 2, len(st) - 1):
                for v in ("t2m_mean", "precip_sum", "ws_mean"):
                    raw = f.loc[(st[s_i], tgt), f"{v}_h{h}"]
                    got = ctx.future_weather[j, s_i, ctx.weather_names.index(v)]
                    if not (np.isnan(raw) and np.isnan(got)) and not np.isclose(raw, got, rtol=1e-4):
                        raise LeakageError(f"{o.date()} h={h} {v}: context has {got}, raw '_h{h}' has {raw}")
        raw1 = f.loc[(st[0], o), "t2m_mean_h1"]
        got1 = ctx.past_weather[-1, 0, ctx.weather_names.index("t2m_mean")]
        if not (np.isnan(raw1) and np.isnan(got1)) and not np.isclose(raw1, got1, rtol=1e-4):
            raise LeakageError("past weather is not the lead-1 column")


def check_scale_history_only(frame: pd.DataFrame, **panel_kw) -> None:
    """MASE scale must not change when observations after the history window are garbage."""
    hi = WINDOWS["history"][1]
    a = Panel(frame, **panel_kw).history_scale()
    b = Panel(_poison_future_obs(frame, hi), **panel_kw).history_scale()
    if not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True):
        raise LeakageError("MASE scaling constants depend on data after the history window")


def check_validation_run_blind_to_test(panel: Panel) -> None:
    """The validation backtest must run on a panel that ends on the last validation day."""
    p = panel.truncate(WINDOWS["validation"][1])
    if p.last_date > pd.Timestamp(WINDOWS["validation"][1]):
        raise LeakageError("truncated panel still contains test days")
    if len(p.context(p.last_date - pd.Timedelta(days=1)).horizons) != 1:
        raise LeakageError("context of the last validation origin sees days beyond the window")


def assert_min_lag(lags, horizon: int = MAX_HORIZON) -> None:
    """For lag-based models (LightGBM): a direct model for horizon h may only use lags >= h
    days of the target (i.e. information available at the origin)."""
    if min(lags) < horizon:
        raise LeakageError(f"lag {min(lags)} < horizon {horizon}: the feature is unknown at forecast time")


def check_same_keys(frames: dict) -> pd.DataFrame:
    """Which (pollutant, station, origin, horizon) keys does each model lack, vs the union?
    Returns a small table; an empty 'missing' column everywhere means identical coverage."""
    keysets = {k: set(map(tuple, v[["pollutant", "station", "origin", "horizon"]].to_numpy()))
               for k, v in frames.items()}
    union = set().union(*keysets.values())
    return pd.DataFrame({"model": list(keysets), "n_keys": [len(s) for s in keysets.values()],
                         "missing": [len(union - s) for s in keysets.values()]})


def run_all_checks(make_forecaster, frame: pd.DataFrame, panel: Panel, forecasts: pd.DataFrame | None = None,
                   n_origins: int = 3, seed: int = 0, **panel_kw) -> None:
    """One call for the real data: alignment, scale, validation blindness, no-peeking on
    validation-window origins (never test origins), and the format of a forecast file."""
    rng = np.random.default_rng(seed)
    lo, hi = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-20")
    cand = pd.date_range(lo, hi)
    origins = pd.DatetimeIndex(sorted(rng.choice(cand, n_origins, replace=False)))
    check_horizon_alignment(frame, panel, origins)
    check_scale_history_only(frame, **panel_kw)
    check_validation_run_blind_to_test(panel)
    check_no_peeking(make_forecaster, frame, origins[:2], **panel_kw)
    if forecasts is not None:
        probs = validate_forecast_frame(forecasts)
        if probs:
            raise LeakageError("forecast file problems: " + "; ".join(probs))
