# evalkit: shared evaluation code (Evaluation lead)

Scores any forecaster on the same rolling origins, stations and days. Built for the
Data-lead files `no2_daily.parquet` / `pm25_daily.parquet` (schema in DATA.md).

Status: 16 tests pass on synthetic data with the DATA.md schema. NOT yet run on the real parquet files.

## First run (needs pandas, pyarrow, matplotlib, pytest)
    python -m pytest -q
    python -m evalkit.cli --no2 no2_daily.parquet --pm25 pm25_daily.parquet --out results_val --split validation
    # leakage checks on the real data:
    python - <<'PY'
    import pandas as pd
    from evalkit import Panel, SeasonalNaive
    from evalkit.leakage import run_all_checks
    f = pd.read_parquet("no2_daily.parquet"); p = Panel(f)
    run_all_checks(lambda panel: SeasonalNaive(), f, p)
    print("all leakage checks passed")
    PY

## Plug a model in
Subclass `Forecaster`, return `ForecastResult(levels, quantiles[S,H,Q])`; see `baselines.py`.
Run: `run_backtest(model, panel, "validation", step=3)`; final: `split="test", final=True` (logged).
Write each model's output with `save_forecasts`; combine files with `cli --extra file1 file2`.

## Forecast file (one row per model x pollutant x station x origin x horizon)
model, variant, pollutant, station, origin, horizon, target_date, point, q<level>...
origin = last observed day d; target_date = d + horizon. Required levels: 0.1 0.25 0.5 0.75 0.9.

## Rules enforced
- model sees obs <= origin only; weather for d+h comes from the `_h{h}` columns; CAMS is not an input
- MASE scale (lag-7 MAE) from the history window only
- validation runs on a panel that ends 2025-10-31; test split needs final=True and is logged
- CAMS (horizons 1-3) and the others are compared on a common sample only

## For model leads (Alice, Lorena)
1. Put the two parquet files in `data/` (names: no2_daily.parquet, pm25_daily.parquet).
2. `python -m venv .venv`, activate it, `pip install pandas numpy pyarrow matplotlib pytest`.
3. `python -m pytest -q` (16 pass) and `python check_real.py` (prints "leakage checks OK").
4. Copy `templates/run_my_model.py`, put your model in the class, run it on `--split validation`.
5. Send the file written in `forecasts/` to Marjorie. Do NOT run `--split test` until I give the go.
Full instructions: the handoff document.
