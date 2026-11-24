# Timestral: model note for Majorie

**Model**
- Timestral-209M (mistralai/Timestral-209M), zero-shot, no fine-tuning
- Weights downloaded 21 Nov 2026, pinned to revision 9874d252ab0aae16f7f7c999f98f98d6ad7d8365

**Context**
- Pollution history from 14 Mar 2024 up to the forecast date d, for BOTH variants (same history --> weather effect not mixed with history length)

**Covariates (weather variant only)**
- 11 weather inputs from ctx (t2m_mean, t2m_min, t2m_max, rh_mean, precip_sum, sp_mean, cloud_mean, swrad_mean, ws_mean, wd_sin, wd_cos) + is_holiday (0/1) as known covariates
- day_of_week as a categorical known covariate
- No gap filling: missing weather values passed as NaN, Timestral handles them natively

**Missing observations**
- Passed as NaN, Timestral handles them natively

**Seed**
- 0 (torch + numpy)

**Runtime per forecast date (84 stations, laptop CPU, measured 21 Nov)**
- zero_shot: 1.2 s
- weather: 38-40 s (same on repeated calls --> no warm-up effect)
- Estimate: validation ~2 min (zero_shot) / ~55 min (weather); test year ~5 min (zero_shot) / ~2.7 h (weather)

**Quantiles**
- 21 levels: 0.01, 0.05, 0.10 ... 0.90 (step 0.05), 0.95, 0.99 --> includes the five required
- Point forecast = median (q0.5)

**Raw vs log (proposal 3.10)**
- Tested on Timestral zero_shot, validation: mean MAE NO2 -0.3%, PM2.5 +0.5% with log --> below the 2% rule
- --> raw values for all AI models and both variants (pre-trained models rescale each series themselves)

**Departures from the template**
- Script lives in ai_models/, next to evaluation_lead/ (not inside it) --> to rerun: unzip ai_models next to your evaluation_lead folder
- History cut to 14 Mar 2024 for both variants (see Context)

**Validation results (own preview with evalkit, 21 Nov, not official)**
- Both files valid: 47,376 rows each
- MAE, ug/m3 (zero_shot --> weather), vs seasonal naive:
  - NO2: day 1 2.57 --> 1.90 (naive 4.07), day 3 2.98 --> 2.18 (naive 3.94), day 7 3.19 --> 2.90 (naive 4.10)
  - PM2.5: day 1 1.70 --> 1.50 (naive 3.41), day 3 2.39 --> 1.95 (naive 3.23), day 7 2.79 --> 2.17 (naive 3.42)
- vs CAMS (error relative to seasonal naive, same days, lower = better):
  - NO2 weather 0.49 / 0.56 / 0.56 vs CAMS 0.67 / 0.68 / 0.78 (days 1-3) --> better than CAMS on all three days
  - PM2.5 weather 0.46 / 0.63 / 0.65 vs CAMS 0.50 / 0.55 / 0.61 --> better on day 1, behind on days 2-3
- 80% range: 71-85% of measurements inside (weather); lowest for NO2 at day 7 (71%) --> slightly too narrow there
- Watch: weather variant over-forecasts NO2 at days 4 and 7 (bias +0.6 and +0.9 ug/m3)

**Test year (run 22-23 Nov 2026, after Majorie's go)**
- Run once per variant with --split test --final, same code and settings as validation (shasum check OK before the run)
- Both files valid: 142,296 rows each
- Full run time, both pollutants, laptop CPU: zero_shot 7 min 35 s, weather 4 h 08 min
- Model revision used: as above, unchanged since validation
- Training-data overlap: this model was released at the end of the test year and may have seen it in training --> Chronos-2 (released Oct 2025) is the clean comparison
