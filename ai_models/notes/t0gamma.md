# t0-gamma: model note for Majorie

**Model**
- t0-gamma (theforecastingcompany/t0-gamma), zero-shot, no fine-tuning, CPU, package tfc-t0 >= 0.6.0
- Weights downloaded 21 Nov 2026, pinned to revision fef67abad3eed4f227c7b536a6e8ee4e9ab1080d
- Default predict settings only: the four optional settings behind its published scores (trim_leading_missing, symmetric_averaging, clip_nonnegative, snap_integers) are OFF

**Context**
- Pollution history from 14 Mar 2024 up to the forecast date d, for BOTH variants (same as Timestral and Chronos-2)

**Covariates (weather variant only)**
- 11 weather inputs from ctx (t2m_mean, t2m_min, t2m_max, rh_mean, precip_sum, sp_mean, cloud_mean, swrad_mean, ws_mean, wd_sin, wd_cos) + holiday (0/1) as known future covariates
- Weekday as six 0/1 columns (mon ... sat, sunday = all zeros): t0 takes no category inputs
- No gap filling: missing weather values passed as NaN

**Missing observations**
- Passed as NaN, t0-gamma reads them as missing

**Seed**
- 0 (torch + numpy)

**Runtime per forecast date (84 stations, laptop CPU, measured 21 Nov)**
- zero_shot: 0.7 s
- weather: 15.8 s
- Estimate: validation ~1 min (zero_shot) / ~22 min (weather); test year ~3 min (zero_shot) / ~65 min+ (weather, longer history)

**Quantiles**
- 19 levels requested: 0.05, 0.10 ... 0.95 --> includes the five required
- Point forecast = median (q0.5)

**Raw vs log**
- Raw values, as for all AI models (log tested on Timestral: below the 2% rule)

**Departures from the template**
- Script lives in ai_models/ next to evaluation_lead/ and uses shared.py (same as the other AI models)
- History cut to 14 Mar 2024 for both variants

**Validation results (own preview with evalkit, 21 Nov, not official)**
- Both files valid: 47,376 rows each
- MAE, ug/m3 (zero_shot --> weather), vs seasonal naive:
  - NO2: day 1 2.64 --> 1.85 (naive 4.07), day 3 3.04 --> 1.97 (naive 3.93), day 7 3.23 --> 2.80 (naive 4.10)
  - PM2.5: day 1 1.72 --> 1.56 (naive 3.41), day 3 2.37 --> 1.91 (naive 3.23), day 7 2.77 --> 2.27 (naive 3.42)
- vs CAMS (error relative to seasonal naive, same days, lower = better):
  - NO2 weather 0.47 / 0.53 / 0.51 vs CAMS 0.67 / 0.68 / 0.78 (days 1-3) --> better than CAMS on all three days
  - PM2.5 weather 0.48 / 0.61 / 0.64 vs CAMS 0.50 / 0.55 / 0.61 --> better on day 1, behind on days 2-3
- 80% range: 79-82% inside at days 1-3; day 7 72% (NO2) and 81% (PM2.5) --> best calibrated of the three at day 7
- Bias close to zero (NO2 +0.08, PM2.5 -0.02)
- vs Chronos-2 (weather): 1-3% higher error but better calibrated ranges at day 7; vs Timestral (weather): lower NO2 error, PM2.5 about equal

**Test year (run 22-23 Nov 2026, after Majorie's go)**
- Run once per variant with --split test --final, same code and settings as validation (shasum check OK before the run)
- Both files valid: 142,296 rows each
- Full run time, both pollutants, laptop CPU: zero_shot 4 min 28 s, weather 1 h 47 min
- Model revision used: as above, unchanged since validation
- Training-data overlap: this model was released at the end of the test year and may have seen it in training --> Chronos-2 (released Oct 2025) is the clean comparison
