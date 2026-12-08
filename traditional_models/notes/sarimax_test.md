# Weather SARIMAX with Causal Station Bias Adjustment

**Model variant:** `sarimax:weather_fixed_params_bias_corrected`  
**Status:** Validation completed; locked test forecasts generated on November 22, 2026. Final test evaluation pending.

## 1. Model specification

One SARIMAX(1,0,1)(1,0,0,7) model is fitted per station and pollutant (84 stations × 2 pollutants = 168 models), with an intercept and the 11 archived meteorological features provided by `evalkit`.

For validation, the initial fitting period is March 14, 2024–June 29, 2025, inclusive. For the locked test, fitting extends through October 30, 2025.

Model coefficients remain fixed after initial fitting. As new observations become available, the Kalman state is updated through each forecast origin without re-estimating the parameters.

Past meteorological inputs use archived lead-1 weather data. Future inputs use the weather forecasts issued for the corresponding prediction horizon.

Station-specific feature scaling is determined using the initial training period and remains fixed. Missing weather values are filled causally using the latest available finite value, with predefined starting defaults. Missing future weather features use the last filled historical value. Missing pollutant observations are handled natively.

No CAMS or calendar features are used.

### Optimization and fitting

The fitting procedure uses:

1. Unconstrained L-BFGS, up to 200 iterations.
2. Constrained L-BFGS, up to 400 iterations, if the first optimization fails.
3. A constrained seasonal autoregressive model or Gaussian weather regression as fallback options, if needed.

**Validation fitting results:**
- 149 successful initial optimizations.
- 19 successful constrained retries.
- No fallback models required.

**Test fitting results:**
- 151 successful initial optimizations.
- 17 successful constrained retries.
- No fallback models required.

The implementation uses NumPy, pandas, SciPy, statsmodels, pyarrow, tqdm and threadpoolctl. The documented environment versions are NumPy 2.5.5, pandas 3.0.1, SciPy 1.18.1 and statsmodels 0.15.0.

No random seed is required for model fitting or bias calibration.

## 2. Causal bias adjustment

The original weather-based SARIMAX exhibited systematic positive forecast bias during validation, particularly at longer prediction horizons.

To reduce this bias, a causal residual-based adjustment is applied to the raw forecasts.

At each forecast origin, the correction uses only previously issued predictions whose target dates are strictly earlier than the current origin and whose actual observations are available.

The forecast error is defined as:

**Error = Raw forecast median − Observed concentration**

For each pollutant and forecast horizon, errors are first averaged across stations within each eligible previous origin. These averages are pooled using four zero-error origin cohorts as shrinkage prior weight.

For each station and horizon, the station-specific adjustment combines its historical errors with the pooled estimate:

**Bias adjustment = (Sum of station errors + 8 × pooled estimate) / (Number of station errors + 8)**

The estimated adjustment is subtracted from both the point forecast and all 19 predictive quantiles.

The correction has the following properties:

- Only previously available information is used.
- The observation on the current forecast-origin date is excluded from bias calibration.
- Residual history starts empty at the beginning of each evaluation split.
- The point forecast remains equal to the 0.5 quantile.
- The 0.05–0.95 quantile grid is preserved.
- Prediction interval widths remain unchanged.

All predictions are expressed in µg/m³.

## 3. Validation results

Validation covers July 1–October 31, 2025, with 41 forecast origins spaced three days apart, 84 stations, two pollutants and seven prediction horizons.

The corrected model generated **47,376 forecast rows**.

The original unadjusted forecasts matched the audited baseline. The corrected version passed the file validation, read-back and causal no-peeking checks, including tests in which unavailable observations were altered without affecting predictions at the corresponding origins. All 16 shared harness tests passed.

### Performance comparison

Results below use the locally reproduced, observation-weighted validation metrics.

| Pollutant | Metric | Original SARIMAX | Bias-corrected SARIMAX |
|---|---|---:|---:|
| NO₂ | MAE | 2.7115 | **2.5810** |
| NO₂ | Bias | +0.9454 | **+0.3029** |
| NO₂ | Mean pinball loss | 1.0243 | **0.9838** |
| NO₂ | 80% coverage | 85.29% | **86.74%** |
| PM₂.₅ | MAE | 2.7879 | **2.5448** |
| PM₂.₅ | Bias | +1.3050 | **+0.6245** |
| PM₂.₅ | Mean pinball loss | 1.0455 | **0.9897** |
| PM₂.₅ | 80% coverage | 92.95% | **93.97%** |

The bias correction reduced MAE by approximately **4.8% for NO₂** and **8.7% for PM₂.₅**.

Positive forecast bias was substantially reduced for both pollutants, although some residual overprediction remains.

The 80% predictive intervals remain conservative, particularly for PM₂.₅, whose empirical coverage exceeds the nominal level.

These improvements were evaluated on the validation period used to develop the correction and should not be interpreted as independently verified test performance.

## 4. Locked test execution

Following approval of the corrected model, the final locked test was executed on November 22, 2026.

**Test period:** November 1, 2025–October 31, 2026  
**Forecast origins:** 122  
**Stations:** 84  
**Pollutants:** NO₂ and PM₂.₅  
**Forecast horizons:** 1–7 days

The test uses the same SARIMAX specification, fitting procedure and causal bias-adjustment methodology selected during validation.

The initial fitting period ends on October 30, 2025. Subsequent available observations update the Kalman states, while the model parameters remain fixed.

The bias-calibration history is initialized empty for the test split, preventing the use of validation residuals as pre-existing calibration information.

### Execution summary

| Item | Result |
|---|---|
| Status | Completed successfully |
| Forecast rows | **142,296** |
| Runtime | **1,357.50 seconds (22 min 38 s)** |
| Successful initial optimizations | 151 |
| Successful constrained retries | 17 |
| Output file | `sarimax_test.parquet` |
| Final evaluation | Pending |

The execution returned:

`OK: 142,296 rows in forecasts/bias_corrected_test/sarimax_test.parquet`

The expected forecast count was obtained.

**No test MAE, bias, pinball loss or coverage results are reported here**, because the locked test evaluation will be performed separately by the evaluation lead.

## 5. Reproducibility

The implementation is stored in:

`templates/run_sarimax_weather.py`

From the project root, the validation run can be reproduced with:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python templates/run_sarimax_weather.py --project . --out forecasts/bias_corrected_validation --workers 2 --split validation
```

The authorized final test was executed with:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python templates/run_sarimax_weather.py --project . --out forecasts/bias_corrected_test --workers 2 --split test --final
```

The final test deliverables are the forecast Parquet file, the final-run log and this methodology document.

## 6. Limitations

SARIMAX primarily models linear temporal and meteorological relationships and may not fully capture nonlinear pollution dynamics or abrupt regime changes.

Model parameters remain fixed between forecast origins, potentially limiting adaptation to changing pollution patterns.

The residual-based correction reduces systematic bias but does not eliminate it entirely. Because it shifts the predictive distribution without changing its width, it does not directly address conservative uncertainty intervals.

Finally, the observed validation improvements may not generalize to the locked test year. Conclusions about final predictive performance and comparisons with AI-based forecasting models must await the independent test evaluation.