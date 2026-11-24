"""python -m evalkit.cli --no2 no2_daily.parquet --pm25 pm25_daily.parquet --out out/ [--split validation|test --final]
Runs the two reference lines (seasonal naive, CAMS), validates the files and writes tables and charts.
Add more forecast files with --extra path.parquet (from Alice / Lorena) to score everything together."""
import argparse
import os

import pandas as pd

from .baselines import SeasonalNaive, cams_forecasts
from .metrics import score_rows
from .panel import load_panels
from .protocol import (load_forecasts, make_origins, run_backtest, save_forecasts,
                       validate_forecast_frame)
from .report import write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no2", required=True)
    ap.add_argument("--pm25", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--extra", nargs="*", default=[], help="forecast files from other models")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    panels = load_panels(a.no2, a.pm25)
    parts = []
    for pol, panel in panels.items():
        parts.append(run_backtest(SeasonalNaive(), panel, a.split, a.step, final=a.final,
                                  log_path=os.path.join(a.out, "test_runs.log")))
        o = make_origins(panel, a.split, a.step)
        parts.append(cams_forecasts(panel, o))
    parts += [load_forecasts(p) for p in a.extra]
    fc = pd.concat(parts, ignore_index=True)
    probs = validate_forecast_frame(fc)
    if probs:
        raise SystemExit("Invalid forecast data: " + "; ".join(probs))
    print("saved", save_forecasts(fc, os.path.join(a.out, f"forecasts_{a.split}.parquet")))
    rows = score_rows(fc, panels, a.split)
    res = write_report(rows, a.out)
    print(res["by_horizon"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
