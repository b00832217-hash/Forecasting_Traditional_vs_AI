# Chronos-2: model note for Majorie

**Model**
- Chronos-2 (amazon/chronos-2), zero-shot, no fine-tuning, CPU
- Released Oct 2025, before the test year --> clean comparison for Timestral
- Weights downloaded 21 Nov 2026, pinned to revision 29ec3766d36d6f73f0696f85560a422f50e8498c

**Context**
- Pollution history from 14 Mar 2024 up to the forecast date d, for BOTH variants (same as Timestral)

**Covariates (weather variant only)**
- 11 weather inputs from ctx (t2m_mean, t2m_min, t2m_max, rh_mean, precip_sum, sp_mean, cloud_mean, swrad_mean, ws_mean, wd_sin, wd_cos) + holiday (0/1) as known covariates
- Weekday as a categorical known covariate ("mon" ... "sun")
- No gap filling: missing weather values passed as NaN
- Each station forecast on its own (cross_learning off, the default)

**Missing observations**
- Passed as NaN, Chronos-2 handles them natively

**Seed**
- 0 (torch + numpy)

**Runtime per forecast date (84 stations, laptop CPU, measured 21 Nov)**
- zero_shot: 0.7 s
- weather: 9.4 s
- Estimate: validation ~1 min (zero_shot) / ~13 min (weather); test year ~3 min (zero_shot) / ~40 min+ (weather, longer history)

**Quantiles**
- 19 levels requested: 0.05, 0.10 ... 0.95 --> includes the five required
- Point forecast = median (q0.5); Chronos-2's own "predictions" column is the mean and is not used

**Raw vs log**
- Raw values, as for all AI models (log tested on Timestral: below the 2% rule)

**Departures from the template**
- Script lives in ai_models/ next to evaluation_lead/ and uses shared.py (same as Timestral)
- History cut to 14 Mar 2024 for both variants

**Validation results (own preview with evalkit, 21 Nov, not official)**
- Both files valid: 47,376 rows each
- MAE, ug/m3 (zero_shot --> weather), vs seasonal naive:
  - NO2: day 1 2.57 --> 1.76 (naive 4.07), day 3 3.00 --> 1.93 (naive 3.93), day 7 3.19 --> 2.73 (naive 4.10)
  - PM2.5: day 1 1.74 --> 1.50 (naive 3.41), day 3 2.43 --> 1.90 (naive 3.23), day 7 2.88 --> 2.21 (naive 3.42)
- vs CAMS (error relative to seasonal naive, same days, lower = better):
  - NO2 weather 0.45 / 0.50 / 0.50 vs CAMS 0.67 / 0.68 / 0.78 (days 1-3) --> better than CAMS on all three days
  - PM2.5 weather 0.46 / 0.61 / 0.64 vs CAMS 0.50 / 0.55 / 0.61 --> better on day 1, behind on days 2-3
- 80% range: 76-79% inside at days 1-3, but only 62% (NO2) and 71% (PM2.5) at day 7 (weather) --> too narrow at long horizons
- vs Timestral (weather): lower NO2 error at every horizon shown (7-11%), PM2.5 about equal; ~4x faster

**Test year (run 22-23 Nov 2026, after Majorie's go)**
- Run once per variant with --split test --final, same code and settings as validation (shasum check OK before the run)
- Both files valid: 142,296 rows each
- Full run time, both pollutants, laptop CPU: zero_shot 3 min 51 s, weather 58 min
- Model revision used: as above, unchanged since validation
- Released Oct 2025, before the test year --> the clean comparison for Timestral and t0-gamma, which may have seen the test year in training
