"""Joint review of the forecast files from all model leads (validation or the final test year).
Run from the evaluation_lead folder:

    python review_validation.py --no2 data/no2_daily.parquet --pm25 data/pm25_daily.parquet \
        --files forecasts/*.parquet forecasts/*.csv.gz --out results_joint

What it does, in order:
  1. Checks every file on its own (format, row count, stations, origins, horizons, quantile levels).
  2. Checks that all files cover exactly the same (pollutant, station, origin, horizon) keys.
  3. Adds the two reference lines (seasonal naive, CAMS) and scores everything together.
  4. Writes tables and charts (same as the cli) plus a model summary and bootstrap comparisons.
With --split test --final it scores the locked test year (only after every model lead has run it).
The default split is validation and never touches the test year.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from evalkit.baselines import SeasonalNaive, cams_forecasts
from evalkit.config import WINDOWS
from evalkit.leakage import check_same_keys
from evalkit.metrics import (aggregate, common_sample, paired_block_bootstrap, relative_mae,
                             score_rows)
from evalkit.panel import load_panels
from evalkit.protocol import (label_of, level_cols, levels_of, load_forecasts, make_origins,
                              run_backtest, validate_forecast_frame)
from evalkit.report import write_report

KEY = ["pollutant", "station", "origin", "horizon"]


def expected_keys(panels, split="validation", step=3):
    """All (pollutant, station, origin, horizon) a complete file must contain."""
    rows = []
    for pol, panel in panels.items():
        p = panel.truncate(WINDOWS["validation"][1]) if split == "validation" else panel
        for o in make_origins(p, split, step):
            ctx = p.context(o)
            for s in ctx.stations:
                for h in ctx.horizons:
                    rows.append((pol, s, o, int(h)))
    return pd.MultiIndex.from_tuples(rows, names=KEY)


def check_file(name, df, expected):
    """Return (list of problems, one-line facts)."""
    problems = list(validate_forecast_frame(df))
    labels = sorted(label_of(df).unique())
    if len(labels) != 1:
        problems.append(f"{len(labels)} labels in one file: {labels}")
    got = pd.MultiIndex.from_frame(df[KEY])
    missing, extra = len(expected.difference(got)), len(got.difference(expected))
    if missing or extra:
        problems.append(f"keys differ from the expected grid: {missing} missing, {extra} unexpected")
    if df["point"].isna().any():
        problems.append(f"{int(df['point'].isna().sum())} missing point forecasts")
    lv = levels_of(df)
    facts = {"file": os.path.basename(name), "label": labels[0] if labels else "?", "rows": len(df),
             "stations": df["station"].nunique(), "origins": df["origin"].nunique(),
             "horizons": f"{df['horizon'].min()}-{df['horizon'].max()}", "levels": len(lv),
             "negative_point_%": round(100 * float((df["point"] < 0).mean()), 2),
             "problems": len(problems)}
    return problems, facts


def bootstrap_table(rows, labels, out):
    """Paired block-bootstrap comparisons on MAE (negative = first is better)."""
    ai = [l for l in labels if l.split(":")[0] in ("timestral", "chronos2", "t0gamma")]
    pairs = []
    for m in sorted({l.split(":")[0] for l in ai}):                       # weather vs zero_shot
        a, b = f"{m}:weather", f"{m}:zero_shot"
        if a in labels and b in labels:
            pairs.append((f"{m}: weather vs zero_shot", a, b))
    for x, y in (("chronos2", "t0gamma"), ("chronos2", "timestral"), ("t0gamma", "timestral")):
        a, b = f"{x}:weather", f"{y}:weather"
        if a in labels and b in labels:
            pairs.append((f"{x} vs {y} (weather)", a, b))
    sar = [l for l in labels if l.startswith("sarimax")]
    ai_w = [l for l in ai if l.endswith(":weather")]
    recs = []
    for pol in sorted(rows["pollutant"].unique()):
        best = (min(ai_w, key=lambda l: rows[(rows.label == l) & (rows.pollutant == pol)]["ae"].mean())
                if ai_w else None)
        todo = list(pairs)
        for sl in sar:
            if best:
                todo.append((f"best AI weather ({best}) vs {sl}", best, sl))
        if best and "cams_mos" in labels:
            todo.append((f"best AI weather ({best}) vs cams_mos", best, "cams_mos"))
        for lg in [l for l in labels if l.startswith("lightgbm")]:       # classical tree model
            for sl in sar:
                todo.append((f"{lg} vs {sl}", lg, sl))
            if best:
                todo.append((f"best AI weather ({best}) vs {lg}", best, lg))
            if "cams_mos" in labels:
                todo.append((f"{lg} vs cams_mos", lg, "cams_mos"))
        for name, a, b in todo:
            for h in range(1, 8):
                if "cams" in b and h > 3:
                    continue
                r = paired_block_bootstrap(rows, a, b, h, pol)
                r.update(comparison=name, pollutant=pol, horizon=h,
                         clear_difference=bool(r["hi"] < 0 or r["lo"] > 0))
                recs.append(r)
    t = pd.DataFrame(recs)[["comparison", "pollutant", "horizon", "mean_diff", "lo", "hi",
                            "clear_difference", "n_origins"]]
    t.to_csv(os.path.join(out, "bootstrap_comparisons.csv"), index=False)
    return t


def contamination_table(rows, out):
    """Monthly MAE of Timestral and t0-gamma relative to Chronos-2 (released before the test year).
    If their relative error drops only in the last months of the test year (after their release),
    that hints at training-data overlap."""
    need = [f"{m}:{v}" for m in ("chronos2", "timestral", "t0gamma") for v in ("weather", "zero_shot")]
    if not all(l in set(rows["label"]) for l in need):
        return None
    c = common_sample(rows[rows["label"].isin(need)], need)
    c = c.assign(month=c["target_date"].dt.to_period("M").astype(str))
    m = c.groupby(["pollutant", "month", "label"])["ae"].mean().unstack("label")
    for v in ("weather", "zero_shot"):
        for x in ("timestral", "t0gamma"):
            m[f"{x}/chronos2 ({v})"] = m[f"{x}:{v}"] / m[f"chronos2:{v}"]
    m = m.reset_index()
    m.to_csv(os.path.join(out, "contamination_check_by_month.csv"), index=False)
    cols = ["pollutant", "month"] + [k for k in m.columns if "/chronos2" in k]
    print("\nRelative MAE vs Chronos-2 by month (1.00 = same; a drop only in the last months hints at overlap):")
    print(m[cols].round(3).to_string(index=False))
    return m


def review(panels, frames, out, split="validation", step=3):
    os.makedirs(out, exist_ok=True)
    expected = expected_keys(panels, split, step)
    print(f"Expected rows per complete file: {len(expected):,}")
    facts, all_ok = [], True
    for name, df in frames.items():
        problems, f = check_file(name, df, expected)
        facts.append(f)
        for p in problems:
            print(f"  PROBLEM {os.path.basename(name)}: {p}")
        all_ok &= not problems
    files = pd.DataFrame(facts)
    files.to_csv(os.path.join(out, "file_checks.csv"), index=False)
    print(files.to_string(index=False))
    same = check_same_keys({os.path.basename(k): v for k, v in frames.items()})
    print("\nCoverage of keys (missing must be 0 for every file):")
    print(same.to_string(index=False))
    all_ok &= bool((same["missing"] == 0).all())

    parts = list(frames.values())
    for pol, panel in panels.items():
        parts.append(run_backtest(SeasonalNaive(), panel, split, step=step, final=(split == "test"),
                                  log_path=os.path.join(out, "reference_runs.log")))
        parts.append(cams_forecasts(panel, make_origins(panel, split, step)))
    fc = pd.concat(parts, ignore_index=True)
    rows = score_rows(fc, panels, split)
    res = write_report(rows, out)

    core = rows[rows["label"] != "cams_mos"]
    same_sample = common_sample(core)
    summary = aggregate(same_sample, by=("label", "pollutant"))
    rel = relative_mae(same_sample, "seasonal_naive", by=("label", "pollutant"))
    summary = summary.merge(rel[["label", "pollutant", "rel_mae"]], on=["label", "pollutant"])
    keep = ["label", "pollutant", "mae", "mase", "rel_mae", "rmse", "bias", "spin_avg", "cover80", "width80", "n_obs"]
    summary = summary[[c for c in keep if c in summary]].sort_values(["pollutant", "mae"])
    summary.to_csv(os.path.join(out, "model_summary.csv"), index=False)
    print("\nModel summary, mean over horizons 1-7 (same days for all models; lower MAE/MASE/rel_mae is better;"
          " cover80 should be near 0.80):")
    print(summary.round(3).to_string(index=False))
    t = bootstrap_table(rows, sorted(set(rows["label"])), out)
    contamination_table(rows, out)
    print("\nBootstrap comparisons written to bootstrap_comparisons.csv; clear differences:",
          int(t["clear_difference"].sum()), "of", len(t))
    print("\nALL FILE CHECKS PASSED" if all_ok else "\nSOME FILE CHECKS FAILED: see PROBLEM lines above")
    return res, summary, t, all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no2", required=True)
    ap.add_argument("--pm25", required=True)
    ap.add_argument("--files", nargs="+", required=True, help="forecast files (shell patterns allowed)")
    ap.add_argument("--out", default="results_joint")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("The test year is locked: add --final once every model lead has run it.")
    paths = sorted({p for pat in a.files for p in glob.glob(pat)})
    skip = [p for p in paths if "_log_" in os.path.basename(p) or "explore" in p]
    if skip:
        print("Skipping (not for scoring):", [os.path.basename(p) for p in skip])
    paths = [p for p in paths if p not in skip]
    frames = {p: load_forecasts(p) for p in paths}
    review(load_panels(a.no2, a.pm25), frames, a.out, a.split, a.step)


if __name__ == "__main__":
    main()
