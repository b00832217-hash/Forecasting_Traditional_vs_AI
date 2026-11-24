"""Constants shared by the whole evaluation. Change them here, nowhere else."""
import numpy as np

# Windows from DATA.md (UTC days, inclusive).
WINDOWS = {
    "pre_history": ("2022-01-01", "2024-03-13"),
    "history": ("2024-03-14", "2025-06-30"),
    "validation": ("2025-07-01", "2025-10-31"),
    "test": ("2025-11-01", "2026-10-31"),
}

MAX_HORIZON = 7          # forecast days 1..7
CAMS_MAX_HORIZON = 3     # CAMS covers horizons 1..3 only
SEASONAL_LAG = 7         # weekly seasonality for seasonal naive and MASE

# 10 weather variables of DATA.md (columns "<var>_h1" ... "<var>_h7").
WEATHER_BASE_VARS = (
    "t2m_mean", "t2m_min", "t2m_max", "rh_mean", "precip_sum",
    "sp_mean", "cloud_mean", "swrad_mean", "ws_mean", "wd_mean",
)
CALENDAR_COLS = ("day_of_week", "month", "day_of_year", "is_weekend", "is_holiday")

# Pinball levels required by the proposal (section 3.13). Every forecast file must
# contain these; the 80 % interval uses 0.1 and 0.9.
REQUIRED_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
# Levels used by the reference baselines. Models may deliver more (e.g. Timestral's 21).
DEFAULT_LEVELS = tuple(round(float(x), 2) for x in np.arange(0.05, 0.951, 0.05))


def qcol(level: float) -> str:
    """Column name of a quantile level, e.g. 0.1 -> 'q0.1'."""
    return f"q{float(level):g}"
