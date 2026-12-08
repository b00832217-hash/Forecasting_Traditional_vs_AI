# Weather LightGBM validation methodology

**Submission.** `lightgbm:weather`, one file for NO₂ and PM₂.₅. No pretrained checkpoint. Seed 42, deterministic column-wise CPU training, **4 fitting threads** in the locally reproduced validation; prediction uses one thread. Exact installed package versions can be retrieved from `run_summary.json` in the local output directory.

## Model and data

LightGBM adds decision trees sequentially. Each tree helps reduce the remaining loss of the ensemble. A tree can learn rules such as different effects of wind at different recent concentrations. SARIMAX models linear weather effects and temporal dependence through a parametric model and its evolving state. LightGBM uses recent history as features and predicts each lead directly.

The training sources are the supplied original NO₂ and PM₂.₅ Parquets alone. One model per pollutant and quantile pools stations and leads; a lead feature lets the trees distinguish the forecast ranges while learning from shared examples. There are 19 final quantile fits per pollutant (38 total); training separate models for all seven horizons and 19 quantiles would require 133 fits per pollutant. The target is the daily pollutant concentration in µg/m³ for a station on day d+h. The feature row represents what was available at the end of day d. Training examples use daily historical origins to make use of the available archive. Validation uses only the official three-day grid.

| Feature group | What the model receives |
|---|---|
| Pollution lags | Observations on d, d−1, d−2, d−3, d−7, d−14, d−21 and d−27. For a target at h days, these are lags h+offset. |
| Rolling summaries | Mean, population standard deviation and finite count over 3, 7, 14 and 28 days ending at d. Means require one finite value and standard deviations require two. |
| Weather | All 11 fields in ctx.weather_names: t2m_mean, t2m_min, t2m_max, rh_mean, precip_sum, sp_mean, cloud_mean, swrad_mean, ws_mean, wd_sin, wd_cos. |
| Calendar and station | Target weekday, month, day of year, weekend and holiday flags, native categorical station ID and numeric forecast lead. |

Training and inference call the same feature function. Each historical training origin uses `Panel.context(d)` with the same archived lead slicing as validation. Future features are obtained from `ctx.future_weather` for the exact target date and lead. The implementation uses the official context weather alignment and asserts the presence of all 11 weather feature columns. An earlier development audit reported matching archived lead-specific weather cells; this audit was not separately repeated in the local VS Code run. No CAMS or observed future weather is used. The forecast method reads only the supplied context and already fitted models.

Native LightGBM missing-value branches handle missing inputs and insufficient early history. A supervised row with a missing observed target is omitted at fitting, with 6,392 NO₂ and 8,140 PM₂.₅ rows omitted. The fitted samples contain 269,380 NO₂ and 267,632 PM₂.₅ rows. Negative observed values and predictions are retained, with no transformation or clipping.

## Time split and model selection

The observation context begins March 14, 2024 and uses up to 28 days per origin. Final fitting targets end June 29, 2025, strictly before the June 30 first validation origin. This is one day inside the handoff's June 30 upper limit and matches the stricter SARIMAX convention. Validation targets are July 1–October 31. Recent observed values may enter later validation feature rows once available. The model coefficients and trees are fixed throughout validation.

Two pre-specified configurations were compared on an internal chronological check. Fit targets end May 31, 2025. The holdout uses origins from June 1 with targets through June 29. Fit only the 0.10, 0.50 and 0.90 quantiles for the search and select by average pinball loss. Official validation outcomes did not select a configuration.

| Parameter | Baseline, selected for both pollutants | More regularized candidate |
|---|---:|---:|
| Learning rate | 0.06 | 0.045 |
| Number of leaves | 23 | 15 |
| Maximum depth | 6 | 5 |
| Minimum rows per leaf | 120 | 240 |
| Feature fraction | 1.00 | 0.85 |
| L1 penalty | 0 | 0.15 |
| L2 penalty | 1 | 4 |
| Boosting rounds | 110 | 150 |

The smaller trees and minimum leaf sizes limit overly specific splits. Internal mean pinball was 0.69788 vs. 0.70677 for NO₂ and 1.57208 vs. 1.57565 for PM₂.₅, baseline then regularized. The winning settings were then fitted once per quantile on all eligible historical rows. In the local VS Code run with four training threads, final fitting took **28.87 s for NO₂** and **27.75 s for PM₂.₅**. Forecasting the 41 validation origins took **6.18 s** and **5.84 s**, respectively (about 0.151 s and 0.142 s per pollutant per origin). These timings exclude other preprocessing, tuning, and checks; see `run_summary.json` for the total runtime.

## Probabilistic forecasts and checks

Train with the quantile objective at 0.05–0.95 in steps of 0.05. Pinball loss penalizes underprediction and overprediction differently depending on the desired quantile. The interval from the 0.10 to the 0.90 quantile is the nominal 80% band. An earlier development run recorded crossing quantiles; the exact crossing counts for this local run are available in `run_summary.json`. The official harness sorts these values within each row and uses the resulting 0.50 quantile as the point. This can move the raw independently fitted median and preserves ordering without guaranteeing coverage.

The original evaluation checks returned `leakage checks OK` locally. The full `pytest` suite should also be run and its result recorded before submission; the terminal output supplied for this run does not establish its result. The original `check_real.py` ran unchanged with date filters applied to its Parquet reads in memory, so the locked rows were never materialized. The runner calls `assert_min_lag` for each lead and every offset and rolling window. Model-specific no-peeking passed for both pollutants. Poisoning target observations after the fit cutoff left the complete training feature matrices and targets identical. The saved Parquet passed the official check and the full-grid and read-back checks. It contains 47,376 finite forecast rows, no duplicate keys, both pollutants, all 84 stations, all seven leads where available, and 41 origins. Forecast units are µg/m³.

The generated `lightgbm_metrics.csv` gives **preliminary** results using evalkit aggregation; Marjorie will produce the official joint comparison. Relative MAE is the geometric mean of station MAE ratios on common rows against the official seasonal-naive forecaster, scored in memory solely for the preview. Features and predictions were not adjusted to reduce measured bias. Interval coverage is below 80%, especially for PM₂.₅. The shared station model and a single internal holdout limit conclusions about transfer to other periods. The eventual test must keep the selected baseline settings and feature rules, and apply the approved training cutoff before the first test origin (October 30, 2025 under the strict convention, within the October 31 limit). The current script runs validation only. The locked period was not read for analysis, tuned on, or forecast.

## Validation results (local VS Code run)

The run completed successfully with **47,376 forecast rows** and passed the script's official validation-grid checks. Both pollutants used the **baseline** hyperparameter configuration, selected using the internal June holdout. The metrics below are preliminary and are not Marjorie's final common-sample comparison.

| Metric | LightGBM NO₂ | LightGBM PM₂.₅ |
|---|---:|---:|
| MAE (µg/m³) | 2.4081 | 2.1397 |
| MASE | 0.4581 | 0.3986 |
| Bias (µg/m³; forecast minus observation) | +0.1146 | −0.1741 |
| Mean pinball loss | 0.9090 | 0.7995 |
| Nominal 80% interval coverage | 75.94% | 69.66% |
| 80% interval mean width (µg/m³) | 7.5734 | 5.6777 |
| RMSE (µg/m³) | 3.1991 | 2.8388 |
| Relative MAE vs. seasonal naive | 0.5959 | 0.6404 |
| Scored observations | 23,397 | 22,975 |

### Comparison with corrected weather SARIMAX (validation only)

| Metric | SARIMAX NO₂ | LightGBM NO₂ | SARIMAX PM₂.₅ | LightGBM PM₂.₅ |
|---|---:|---:|---:|---:|
| MAE | 2.5810 | **2.4081** | 2.5448 | **2.1397** |
| Bias | +0.3029 | **+0.1146** | +0.6245 | **−0.1741** |
| Mean pinball | 0.9838 | **0.9090** | 0.9897 | **0.7995** |
| 80% coverage | 86.74% | 75.94% | 93.97% | 69.66% |

LightGBM reduced validation MAE by approximately **6.7% for NO₂** and **15.9% for PM₂.₅**, relative to corrected SARIMAX. Absolute bias was also smaller, and mean pinball loss improved. However, the LightGBM 80% prediction intervals **undercovered**, especially for PM₂.₅; the better point accuracy does not imply well-calibrated uncertainty. These comparisons use the separately reported validation summaries; Marjorie will confirm the official comparison on the joint common sample.

## Reproduce on Windows (VS Code / PowerShell)

Open the existing `evaluation_lead` project directory containing `data/`, `evalkit/`, `check_real.py`, `templates/` and `.venv/`. Place `run_lightgbm.py` in `templates/`. Activate the existing virtual environment and install LightGBM if needed:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install lightgbm
python -m pytest -q
$env:PYTHONPATH = (Get-Location).Path
python templates/run_lightgbm.py --project . --out forecasts/lightgbm_validation --check-real-only
python templates/run_lightgbm.py --project . --out forecasts/lightgbm_validation --threads 4 --split validation
```

The last command generates `forecasts/lightgbm_validation/lightgbm_weather_validation.parquet`, `lightgbm_metrics.csv`, `tuning_metrics.csv` and `run_summary.json`. It also writes `lightgbm_validation.parquet`, an identical convenience copy; **submit only the official-name weather file**.

## Submission and status

Send Marjorie `lightgbm_weather_validation.parquet`, `run_lightgbm.py`, and this methodology note. The validation output has passed the script's forecast-format and grid checks. The locally computed metrics are preliminary; Marjorie is responsible for official scoring and model comparisons. **The locked test period has not been run for LightGBM.** The current runner supports validation only. After Marjorie's authorization, a separate test-capable implementation must be checked and frozen in accordance with the handoff before a single logged final run; no test metrics are claimed here.
