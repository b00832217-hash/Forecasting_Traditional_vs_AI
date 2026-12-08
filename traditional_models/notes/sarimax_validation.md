# Weather SARIMAX with causal station bias adjustment

Variant `sarimax:weather_fixed_params_bias_corrected`. July–October 2025 validation submission. The locked test year was not run.

## Model

One SARIMAX(1,0,1)(1,0,0,7) per station and pollutant, with an intercept and the 11 archived meteorological features from evalkit. The initial validation fit uses March 14, 2024–June 29, 2025 inclusive. Subsequent observations update the Kalman state through each origin with fixed coefficients. Past weather uses archived lead-1 inputs. Future weather uses forecasts issued for the corresponding target lead. The station-specific scaling is fixed from initial training. Weather gaps use the latest finite value for that station and feature, with fixed starting defaults. Missing future weather features use the last filled historical value. Pollutant NaNs are handled natively. No CAMS or calendar inputs.

The fit policy is identical to the audited baseline. Unconstrained L-BFGS up to 200 iterations is followed, if necessary, by constrained L-BFGS up to 400 iterations. The next options are a constrained seasonal AR model and Gaussian weather regression. There were 149 successful first fits and 19 successful constrained retries. Neither fallback was used. Package versions are numpy 2.5.5, pandas 3.0.1, scipy 1.18.1, statsmodels 0.15.0. No random seed is required for fitting or calibration.

## Bias adjustment

Keep the raw forecasts issued at each earlier origin. For the current origin, use a past error only if its target date is strictly earlier than the origin and its observation is present. The origin day's observation can update the Kalman state but does not enter the bias correction. Define the error as the raw forecast median minus the observation.

For each pollutant and lead, take the mean error across stations within each past origin. Sum those means and divide by the number of contributing origins plus four. This is the pooled estimate, with four zero-error origin cohorts of prior weight. For a particular station and lead, add eight times the pooled estimate to the sum of its observed errors, then divide by its error count plus eight. Subtract the resulting shift from all 19 Gaussian quantiles and the point forecast. If no errors are available, use a shift of zero. The residual history starts empty at the beginning of each split. Forecasts are in µg/m³ and the point equals the 0.5 quantile. The 0.05–0.95 grid and interval widths are preserved.

## Validation and reproducibility

The full rerun gave 47,376 rows for both pollutants, 84 stations and 41 three-day origins. The unadjusted rerun matched the audited baseline. The corrected run passed the file and read-back checks, with no missing values or duplicate forecast keys. Altering unavailable observations at five sampled origins left every corrected quantile for those origins identical. All 16 shared harness tests passed. Runtime was 116.15 s locally with 12 workers, of which 2.93 s was the adjustment itself.

Station-weighted evalkit results on identical rows:

| Pollutant | MAE before → after | Bias before → after | Mean pinball before → after | 80% coverage before → after |
|---|---:|---:|---:|---:|
| NO₂ | 2.7115 → 2.5810 | +0.9454 → +0.3029 | 1.0243 → 0.9838 | 85.29% → 86.74% |
| PM₂.₅ | 2.7879 → 2.5448 | +1.3050 → +0.6245 | 1.0455 → 0.9897 | 92.95% → 93.97% |

This adjustment improves the central forecast on validation. PM₂.₅ intervals remain conservative. Neither the improvement nor the interval behavior has been independently confirmed in the locked year.

Put the script alongside the shared evalkit and data directories and run `python run_sarimax_weather.py --project . --out bias_corrected_validation` with the versions above plus pyarrow, tqdm and threadpoolctl. The same script supports the authorized final split, with fitting through October 30, 2025, state updates beginning October 31, an empty initial residual history, and the evalkit final-run log.
