# Traditional air pollution forecasts

This contribution contains the SARIMAX and LightGBM baselines for the team's comparison with pre-trained time-series models. Both predict daily NO₂ and PM2.5 in µg/m³ for 84 French monitoring stations at horizons of one to seven days.

## Models

**SARIMAX.** One SARIMAX(1,0,1)(1,0,0,7) fit per station and pollutant (168 per phase). Eleven archived weather predictors enter as exogenous regressors, including sine and cosine of wind direction. Historical regressors use lead-one weather. Future regressors use the archived forecast for the corresponding issue date and lead. The model uses no calendar features. Parameters are fixed after fitting and the Kalman state is updated sequentially with observations available through each origin.

For each pollutant and lead, let (e) be the raw forecast median minus the observed value. Use earlier forecasts with observed targets strictly before the current origin. Let (P) be the sum of eligible origin-level mean errors divided by the number of eligible origin cohorts plus **4**. At a station, subtract **(sum of its eligible errors + 8 × P) / (number of its eligible errors + 8)** from the point and every quantile. Empty histories give zero adjustment. Each phase starts with an empty error history. The shift preserves interval widths.

**LightGBM.** Quantile regression pools stations and horizons. It fits one model per pollutant and quantile (38 final models per phase). The 38 inputs comprise station and lead, eight pollution lags, 12 rolling statistics, 11 weather predictors, and five calendar features. The chronological tuning fit used targets through 31 May 2025, and the internal holdout used origins from 1 June with targets through 29 June 2025. Two configurations were compared on mean pinball loss at quantiles 0.10, 0.50 and 0.90. Both pollutants selected the baseline. The test runner freezes this configuration and sorts each row's predicted quantiles to remove crossing. The point estimate is the resulting median.

| LightGBM setting | Value for both pollutants |
|---|---|
| Learning rate / leaves / max depth | 0.06 / 23 / 6 |
| Minimum rows per leaf / feature fraction | 120 / 1.0 |
| L1 / L2 / boosting rounds | 0 / 1 / 110 |
| Reproducibility | Seed 42, deterministic column-wise CPU training, four fit threads and one prediction thread |

## Shared inputs and protocol

Use the sibling [evaluation_lead](../evaluation_lead/) directory and its existing `data/no2_daily.parquet` and `data/pm25_daily.parquet`. Both files in the repository snapshot contain the archived weather columns for leads 1–7 and the calendar fields. If the panels are absent from your checkout, obtain the exact copies from the team data or evaluation lead. Use the same frozen panel and preserve the archived forecast vintages.

Each phase uses three-day-spaced origins and the shared evaluation windows. Training cutoffs are 29 June 2025 for validation and 30 October 2025 for the locked test. Validation targets run 1 July–31 October 2025 (41 origins). Locked-test targets run 1 November 2025–31 October 2026 (122 origins). Exported rows stop at the phase boundary. Both models export 19 quantiles from 0.05 to 0.95 and use only observations available by the origin. LightGBM bounds training labels by the cutoff and fits before loading its test panel. The detailed notes describe the model-specific leakage checks.

## Environment and commands

From the repository root in PowerShell, create an isolated environment. The requirements file records package versions from the execution summaries and leaves undocumented versions unpinned. LightGBM recorded Python 3.13.15. SARIMAX's Python version was not recorded in its run summaries. Installation and end-to-end execution were not independently tested during packaging.

```powershell
python -m venv .venv-traditional
.\.venv-traditional\Scripts\Activate.ps1
python -m pip install -r traditional_models/requirements_traditional.txt
$env:PYTHONPATH = (Resolve-Path .\evaluation_lead).Path
```

Validation reproduction, using new output paths:

```powershell
python traditional_models/run_sarimax_weather.py --project evaluation_lead --out reproduction/sarimax-validation --workers 2 --split validation
python traditional_models/run_lightgbm.py --project evaluation_lead --out reproduction/lightgbm-validation --threads 4 --split validation
```

**Locked-test reproduction for instructors only.** Use only with the evaluation lead's approval and fresh output directories. These commands were reviewed against the source and were never executed during the audit.

```powershell
python traditional_models/run_sarimax_weather.py --project evaluation_lead --out reproduction/sarimax-test --workers 2 --split test --final
python traditional_models/run_lightgbm_test.py --project evaluation_lead --out reproduction/lightgbm-test --threads 4 --split test --final
```

## Archived outputs

| Directory | Contents |
|---|---|
| `forecasts/` | Four unchanged Parquets, one per model and phase. Each validation file has 47,376 rows. Each test file has 142,296 rows. |
| `diagnostics/` | Run summaries, SARIMAX fit and weather-missingness diagnostics, local validation metrics, LightGBM tuning results, and final-run logs. |
| [notes/](notes/README.md) | Detailed validation and test methodology, with context for historical references. |

Generated row counts describe forecast coverage. Official scoring joins available observations and uses the evaluation lead's applicable common sample, so scoring counts can differ. The packaged LightGBM metrics describe local validation only.

The execution summaries give 106.22 s for LightGBM validation and 133.72 s for its locked test. SARIMAX took 675.05 s for validation and 1,357.50 s for the locked test, using two workers with one numerical-library thread per worker. The CPU model was not recorded. These locally recorded times have different timer scopes and should be treated as descriptive.
