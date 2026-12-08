"""Settings and helpers shared by the three data-pipeline notebooks.

Every rule in this file is justified in DATA.md (section "Decision log").
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

# Fixed data cut-off: nothing published after this date is requested.
DATA_CUTOFF = pd.Timestamp("2026-11-16")

# Output period and evaluation windows (inclusive bounds, UTC calendar days).
OUTPUT_START, OUTPUT_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-10-31")
WINDOWS = {
    "history": (pd.Timestamp("2024-03-14"), pd.Timestamp("2025-06-30")),
    "validation": (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-31")),
    "test": (pd.Timestamp("2025-11-01"), pd.Timestamp("2026-10-31")),
}
TEST_START = WINDOWS["test"][0]

POLLUTANTS = {"NO2": 8, "PM2.5": 6001}
FILE_NAMES = {"NO2": "no2", "PM2.5": "pm25"}

# EEA parquet timestamps are equivalent to start-of-hour in UTC+1 (CET without
# daylight saving) for every country; French data are reported in UTC (notebook 01).
EEA_LABEL_SHIFT = pd.Timedelta("1h")  # true UTC start = Start - EEA_LABEL_SHIFT

# Daily-mean rule (decided in notebook 01 on pre-test data).
MIN_HOURS = 18  # minimum valid hourly values (EEA Validity > 0) for a daily mean

# Station selection (notebook 01): daily coverage on pre-test windows.
MIN_COVERAGE_HIST_VAL = 0.85  # HISTORY + VALIDATION, each pollutant
MIN_COVERAGE_VAL = 0.75  # VALIDATION alone, each pollutant

# Isolated-spike flag (notebook 01): neighbours within NEIGHBOUR_KM.
NEIGHBOUR_KM = 75
MIN_NEIGHBOURS = 2
SPIKE_Z = 6.0  # robust z of (station - neighbour median)
SPIKE_RATIO = 2.0  # station value > SPIKE_RATIO x neighbour maximum


def window_of(dates: pd.Series) -> pd.Series:
    """Label each date with its evaluation window ('pre_history' before HISTORY)."""
    out = pd.Series("pre_history", index=dates.index, dtype="object")
    for name, (start, end) in WINDOWS.items():
        out[(dates >= start) & (dates <= end)] = name
    return out


def station_code(sampling_point: pd.Series) -> pd.Series:
    """EEA sampling point ('FR/SPO-FR04143_8', 'SPO-FR04143_8') -> station EoI code 'FR04143'."""
    return sampling_point.str.extract(r"SPO-([A-Z]{2}\d{5})_", expand=False)


def load_eea_hourly(pollutant: str, stations=None) -> pd.DataFrame:
    """Read cached EEA parquet files (E1a verified + E2a up-to-date) for one pollutant.

    Returns one row per station and hour with the UTC start of the hour,
    the value, the validity (Validity > 0), the source dataset and the EEA
    verification code (1 verified, 2 preliminary verified, 3 not verified).
    """
    frames = []
    for source in ("E1a", "E2a"):
        for f in sorted((RAW / "eea" / source).glob(f"*_{POLLUTANTS[pollutant]}.parquet")):
            st = station_code(pd.Series([f.name])).iloc[0]
            if stations is not None and st not in stations:
                continue
            d = pd.read_parquet(f, columns=["Samplingpoint", "Start", "Value", "Validity", "Verification"])
            frames.append(pd.DataFrame({
                "station": st, "sampling_point": d.Samplingpoint,
                "time_utc": d.Start - EEA_LABEL_SHIFT, "value": pd.to_numeric(d.Value),
                "valid": d.Validity > 0, "source": source, "verification": d.Verification}))
    h = pd.concat(frames, ignore_index=True)
    return h[(h.time_utc >= OUTPUT_START) & (h.time_utc < OUTPUT_END + pd.Timedelta("1D"))]


def daily_mean(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly (station, time_utc, value, valid) -> daily mean per UTC day.

    `time_utc` is the start of the hourly averaging period. A daily mean is
    computed only when at least MIN_HOURS valid values exist.
    """
    h = hourly[hourly["valid"]].assign(date=hourly["time_utc"].dt.floor("D"))
    d = h.groupby(["station", "date"])["value"].agg(obs="mean", n_hours="count").reset_index()
    d.loc[d["n_hours"] < MIN_HOURS, "obs"] = float("nan")
    return d


def neighbour_pairs(stations: pd.DataFrame) -> pd.DataFrame:
    """All ordered pairs of stations (columns station, lat, lon) closer than NEIGHBOUR_KM."""
    lat, lon = np.radians(stations.lat.to_numpy()), np.radians(stations.lon.to_numpy())
    a = (np.sin((lat[:, None] - lat[None]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2)
    km = 2 * 6371 * np.arcsin(np.sqrt(a))
    i, j = np.nonzero((km < NEIGHBOUR_KM) & (km > 0))
    ids = stations.station.to_numpy()
    return pd.DataFrame({"station": ids[i], "neighbour": ids[j], "km": km[i, j]})


def flag_isolated_spikes(daily: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Add neighbour statistics and `flag_isolated_spike` to daily means (station, date, obs).

    A day is flagged when the station is far above its neighbours on that day:
    robust z-score of (obs - neighbour median) above SPIKE_Z (centre = median,
    scale = 1.4826 x median absolute deviation of that difference) AND obs above SPIKE_RATIO
    times the highest neighbour. Regional episodes (neighbours high too) are
    therefore not flagged. The centre and scale of the difference are
    estimated on pre-test days only, so test-year data never change the rule.
    Stations with fewer than MIN_NEIGHBOURS reporting neighbours on a day
    are never flagged.
    """
    nb = pairs.merge(daily[["station", "date", "obs"]].rename(columns={"station": "neighbour", "obs": "nb_obs"}),
                     on="neighbour").dropna(subset=["nb_obs"])
    stats = nb.groupby(["station", "date"]).nb_obs.agg(nb_median="median", nb_max="max", nb_count="count")
    out = daily.merge(stats.reset_index(), on=["station", "date"], how="left")
    diff = out.obs - out.nb_median
    pre = out.date < TEST_START  # centre and scale from pre-test days only
    centre = out.station.map(diff[pre].groupby(out.station[pre]).median())
    scale = 1.4826 * out.station.map((diff - centre)[pre].abs().groupby(out.station[pre]).median())
    z = (diff - centre) / scale
    out["flag_isolated_spike"] = ((out.nb_count >= MIN_NEIGHBOURS) & (z > SPIKE_Z)
                                  & (out.obs > SPIKE_RATIO * out.nb_max)).fillna(False)
    return out


def download(url: str, dest: Path, *, params=None, json=None, method="GET", tries=8) -> Path:
    """Download `url` to `dest` unless it already exists (resumable, idempotent).

    Retries with exponential back-off on HTTP 429/5xx and network errors.
    A generic User-Agent is sent because the EEA metadata server rejects the
    default one of `requests`. Writes to a temporary file first so an
    interrupted run never leaves a truncated file behind.
    """
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            r = requests.request(method, url, params=params, json=json, timeout=300,
                                 headers={"User-Agent": "aq-forecast-course-pipeline/1.0"})
            if r.status_code == 429 or r.status_code >= 500:
                # the body carries the server's reason (e.g. which rate limit was hit)
                raise requests.HTTPError(f"HTTP {r.status_code} {r.text[:200]}", response=r)
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.rename(dest)
            return dest
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as err:
            status = getattr(getattr(err, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            wait = min(60 * 2**attempt, 3600) if status == 429 else 5 * 2**attempt
            print(f"{err} for {dest.name}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")
