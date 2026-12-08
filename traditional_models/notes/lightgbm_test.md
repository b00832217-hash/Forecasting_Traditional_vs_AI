# LightGBM Weather-Enhanced Forecasting — Methodology and Final Test Report

**Project:** Air Quality Forecasting — DSBA M2  
**Model:** LightGBM Quantile Regression  
**Pollutants:** NO₂ and PM₂.₅  
**Status:** Validation completed; final test executed following evaluation-lead authorization  
**Final execution date:** November 23, 2026

## 1. Objective

The objective is to forecast daily NO₂ and PM₂.₅ concentrations across 84 monitoring stations in France, for forecast horizons of 1–7 days.

The approach uses gradient-boosted decision trees with historical pollution measurements, archived meteorological forecasts, calendar information and station identifiers.

The model produces probabilistic forecasts through 19 conditional quantiles, together with a point prediction defined by the median (0.50 quantile).

## 2. Model Architecture

A pooled LightGBM model is trained separately for each pollutant and quantile.

For each pollutant, 19 quantile regression models are fitted at levels 0.05, 0.10, ..., 0.95.

This results in 38 fitted LightGBM models across the two pollutants.

Forecast horizon is included as a numerical feature, allowing each model to learn relationships across horizons rather than fitting separate models for each horizon.

Station identifiers are represented as categorical features.

The point forecast is the predicted median. Quantile predictions are ordered before submission to ensure non-crossing predictive distributions.

## 3. Feature Engineering

The feature set comprises:

**Historical pollution features**
- Observations at lags 0, 1, 2, 3, 7, 14, 21 and 27 days relative to the forecast origin.
- Rolling means over 3, 7, 14 and 28 days.
- Rolling standard deviations over the same windows.
- Counts of available observations within each rolling window.

**Archived meteorological forecasts**

Eleven weather variables are obtained from the official evaluation context:

1. Mean temperature (`t2m_mean`)
2. Minimum temperature (`t2m_min`)
3. Maximum temperature (`t2m_max`)
4. Mean relative humidity (`rh_mean`)
5. Total precipitation (`precip_sum`)
6. Mean surface pressure (`sp_mean`)
7. Mean cloud cover (`cloud_mean`)
8. Mean shortwave radiation (`swrad_mean`)
9. Mean wind speed (`ws_mean`)
10. Wind direction sine (`wd_sin`)
11. Wind direction cosine (`wd_cos`)

These features are taken from `ctx.future_weather`, preserving the archived forecast information available through the evaluation framework.

**Calendar and contextual features**
- Forecast lead (horizon)
- Station identifier
- Day of week
- Month
- Day of year
- Weekend indicator
- Holiday indicator

Missing numerical features are retained as missing values for LightGBM handling. Infinite values are converted to missing values.

## 4. Fixed Hyperparameter Configuration

The previously selected baseline configuration is used for both pollutants.

| Hyperparameter | Value |
|---|---:|
| Learning rate | 0.06 |
| Number of leaves | 23 |
| Maximum depth | 6 |
| Minimum data in leaf | 120 |
| Feature fraction | 1.0 |
| L1 regularization | 0.0 |
| L2 regularization | 1.0 |
| Boosting rounds | 110 |
| Random seed | 42 |
| Training threads | 4 |
| Objective | Quantile regression |

The baseline configuration was selected during the validation development process and frozen before the final test.

No new hyperparameter tuning, calibration or model selection was performed using the locked test period.

## 5. Validation Protocol

The validation experiment used the following temporal boundaries:

| Parameter | Date |
|---|---|
| Training cutoff | June 29, 2025 |
| First forecast origin | June 30, 2025 |
| Last validation target | October 31, 2025 |

The validated implementation generated 47,376 forecast rows.

The locally recorded validation metrics were:

| Metric | NO₂ | PM₂.₅ |
|---|---:|---:|
| MAE | 2.4081 | 2.1397 |
| RMSE | 3.1991 | 2.8388 |
| MASE | 0.4581 | 0.3986 |
| Bias | +0.1146 | −0.1741 |
| Mean pinball loss | 0.9090 | 0.7995 |
| 80% interval coverage | 75.94% | 69.66% |

These metrics describe validation performance only. They are not final-test performance estimates.

## 6. Final Test Protocol

The final test was executed after explicit authorization from the evaluation lead.

The approved test boundaries were:

| Parameter | Date |
|---|---|
| Training cutoff | October 30, 2025 |
| First forecast origin | October 31, 2025 |
| First forecast target | November 1, 2025 |
| Last forecast target | October 31, 2026 |

The test uses the previously frozen baseline configuration for both pollutants.

The official `evalkit.run_backtest` procedure is called with:

- `split='test'`
- `step=3`
- `final=True`
- A shared `test_runs.log`

The test schedule comprises 122 forecast origins, covering seven horizons for each of the 84 monitoring stations and two pollutants.

Expected forecast rows:

122 × 7 × 84 × 2 = **142,296**

The script fits the LightGBM models before loading the full final-test panel. Model parameters are not refitted using locked-test observations.

## 7. Data Leakage Prevention

Several safeguards are implemented:

- Supervised training targets are restricted to the training cutoff.
- Historical pollution features are constructed from observations available at the forecast origin.
- Meteorological predictors are sourced through the official evaluation context.
- Training features and labels are checked for invariance when observations after the training cutoff are deliberately altered.
- The official `check_no_peeking` utility is invoked.
- Forecast context alignment and lag availability are checked.
- The final-test panel is loaded only after model fitting.
- No final-test performance metrics are calculated locally.

These controls support the temporal integrity of the forecasting protocol.

## 8. Final Test Execution Environment

The final test was executed locally using the following environment, as recorded in `run_summary_test.json`:

| Component | Version / Setting |
|---|---|
| Python | 3.13.15 |
| LightGBM | 4.7.0 |
| pandas | 3.1.1 |
| NumPy | 2.5.5 |
| PyArrow | 26.0.1 |
| Training threads | 4 |
| Random seed | 42 |

**Total execution time:** 133.72 seconds (approximately 2 minutes and 14 seconds).

The execution summary reports `checks: passed`.

## 9. Final Test Execution Results

| Execution property | NO₂ | PM₂.₅ |
|---|---:|---:|
| Configuration | Baseline | Baseline |
| Training rows | 340,773 | 337,779 |
| Missing training labels excluded | 7,323 | 10,317 |
| Missing training weather values | 0 | 0 |
| Final model fitting time | 32.01 s | 29.97 s |
| Forecasting time | 15.92 s | 14.78 s |
| Pre-sorting quantile crossing rows | 63,085 | 65,853 |
| Quantile models | 19 | 19 |
| Boosting iterations per model | 110 | 110 |

The final output contains **142,296 forecast rows**, as reported and checked by the execution script.

The official `test_runs.log` contains two entries:

- November 23, 2026, 22:20:11 — LightGBM, weather, NO₂, step=3
- November 23, 2026, 22:21:03 — LightGBM, weather, PM₂.₅, step=3

Both entries correspond to the approved final-test procedure.

## 10. Output Artifacts

The final test generated:

- `lightgbm_weather_test.parquet` — final probabilistic forecasts.
- `test_runs.log` — official execution record.
- `run_summary_test.json` — environment, model configuration and execution metadata.

The forecasts were generated under the approved protocol, without further tuning or modification.

## 11. Pytest Verification

**Status: Pending documentation.**

The evaluation lead requested the result of the official pytest suite, with an expected outcome of 16 passed tests.

The pytest output has not yet been provided for inclusion in this report. No pytest result is claimed here.

## 12. Limitations and Evaluation Status

This report documents model design, validation performance, final-test execution and procedural compliance.

Final-test accuracy, calibration, bias and probabilistic scoring are intentionally not reported. These require the official evaluation of the locked test targets by the evaluation lead.

The final-test forecasts must remain unchanged following execution.

## 13. Conclusion

The weather-enhanced LightGBM forecasting pipeline was validated and subsequently executed on the approved final-test period using fixed baseline hyperparameters.

The recorded final execution used the required software environment, produced the expected number of forecast rows and generated the two required official log entries.

The model is ready for evaluation-lead scoring, subject to submission of the outstanding pytest evidence.