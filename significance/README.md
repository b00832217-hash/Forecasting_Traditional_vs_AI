# Significance tests and supporting analyses (report appendices A, B, D and E)

These scripts recompute the numbers in the report from the forecast files, with the shared evaluation code (`evaluation_lead/evalkit`). They change no forecast and train no model.

## Files needed

- `ai_models/forecasts/`: the AI test files (`<model>_weather_test.parquet`, `<model>_zero_shot_test.parquet`), the validation files, and `explore/` (history-length and Timestral-28M runs)
- `evaluation_lead/`: evalkit and `data/no2_daily.parquet`, `data/pm25_daily.parquet`
- `traditional_models/forecasts/`: `sarimax_test.parquet` and `lightgbm_weather_test.parquet`

## Run, from the repository folder

```
python significance/score_all.py     # scores all models --> output/rows.parquet; Table 1, Table 2, Appendices B and D
python significance/tests.py         # Appendix A: bootstrap and Diebold-Mariano tests --> output/tests.csv
python significance/appendix_e.py    # Appendix E: polluted days, months vs CAMS, history and size, overlap, weekends
```

The seasonal naive reference is rebuilt with the official `run_backtest` (deterministic); its run is logged in `output/naive_rebuild.log`.

## Tests (Appendix A)

- Series: for models a and b, |error a| - |error b| on the rows both have, averaged over stations (and days ahead) per forecast date --> 122 dates (115 with CAMS)
- Paired moving-block bootstrap: blocks of 5 forecast dates, 2,000 resamples, 95% interval (evalkit `paired_block_bootstrap`)
- Diebold-Mariano: Newey-West variance with 4 lags, t distribution with n - 1 degrees of freedom; per-day p-values corrected with Holm
- Robustness: 0 and 8 lags, bootstrap blocks of 3 and 10
