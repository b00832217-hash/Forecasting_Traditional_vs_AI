# Data

Daily NO2 and PM2.5 at French urban-background stations, with the CAMS
benchmark forecast, ECMWF weather forecasts and calendar features. Built by the
notebooks in `notebooks/01_data_pipeline/` (see `README.md`).

## 1. Sources

| Source | What | Access |
|---|---|---|
| EEA station metadata | `PanEuropean_metadata.csv`: station type and area, coordinates, altitude, time zone | <https://discomap.eea.europa.eu/map/fme/metadata/PanEuropean_metadata.csv> |
| EEA hourly observations | parquet per sampling point; dataset 2 = **E1a** (verified, 2013–2025), 1 = **E2a** (up-to-date, unverified, 2026), 3 = AirBase (≤ 2012, only checked) | EEA Air Quality Download Service API, `POST /ParquetFile/urls` at <https://eeadmz1-downloads-api-appservice.azurewebsites.net> |
| CAMS benchmark | *CAMS European air quality forecasts optimised at observation sites*, type `mos_optimised`, hourly, lead hours 0–95, issue dates from 2024-01-17 | Atmosphere Data Store, dataset `cams-europe-air-quality-forecasts-optimised-at-observation-sites` (CC-BY-4.0) |
| Weather forecasts | Open-Meteo Previous Runs API, model `ecmwf_ifs025` (ECMWF IFS 0.25° open data), `<variable>_previous_day1…7`, hourly, UTC (CC-BY-4.0) | <https://previous-runs-api.open-meteo.com/v1/forecast> |
| Holidays | French public holidays, `holidays` Python package | – |

`DATA_CUTOFF` = 2026-11-16: no request asks for data after this date.
All raw files of the current version were downloaded on 2026-11-18
(about 1.3 GB in `data/raw/`).

## 2. Windows

| Window | Dates (UTC days) | Use |
|---|---|---|
| pre_history | 2022-01-01 – 2024-03-13 | observations only (lags, seasonal naive); no forecasts |
| history | 2024-03-14 – 2025-06-30 | training |
| validation | 2025-07-01 – 2025-10-31 | tuning |
| test | 2025-11-01 – 2026-10-31 | final evaluation only |

All decisions below were taken on data before 2025-11-01. Notebook 01 asserts
that its exploration frame ends before the test year.

## 3. Output files

`data/processed/no2_daily.parquet` and `pm25_daily.parquet`: one row per
station and UTC day, 84 stations × 1765 days = 148 260 rows, 90 columns.
`data/processed/stations.csv`: the panel (coordinates, altitude, time zone,
network, coverage in history + validation and in validation, sampling points).
`data/processed/seasonal_cycle.png`: monthly cycle for the data slide
(history + validation only).

| Column(s) | Meaning |
|---|---|
| `station`, `date`, `pollutant` | EEA station code (e.g. `FR01011`), UTC day, `NO2` or `PM2.5` |
| `obs` | daily mean, µg/m³, of valid hours; empty if fewer than 18 valid hours |
| `n_hours` | number of valid hourly values that day (0–24) |
| `obs_source` | `E1a` (verified) or `E2a` (up-to-date, unverified) |
| `is_preliminary` | `True` for E2a values (all of 2026); may be revised by the EEA |
| `flag_negative` | daily mean below 0 (value kept) |
| `flag_isolated_spike` | day far above all neighbouring stations (value kept, rule in section 4) |
| `nb_median`, `nb_count` | median and number of neighbouring stations reporting that day |
| `cams_h1` … `cams_h3` | CAMS daily mean, µg/m³, for horizon h = run issued on D − h, lead day h |
| `<var>_h1` … `<var>_h7` | weather forecast for day D from runs initialised on day D − h (section 4) |
| `window` | pre_history / history / validation / test |
| `day_of_week` (0 = Monday), `month`, `day_of_year`, `is_weekend`, `is_holiday` | calendar |

Weather variables per lead: `t2m_mean`, `t2m_min`, `t2m_max` (°C), `rh_mean`
(%), `precip_sum` (mm), `sp_mean` (surface pressure, hPa), `cloud_mean` (%),
`swrad_mean` (shortwave radiation, W/m²), `ws_mean` (10 m wind speed, km/h),
`wd_mean` (10 m wind direction, °, direction of the daily mean wind vector).

Availability (share of station-days):

| | pre_history | history | validation | test |
|---|---|---|---|---|
| NO2 `obs` | 0.961 | 0.977 | 0.987 | 0.978 |
| PM2.5 `obs` | 0.941 | 0.971 | 0.970 | 0.974 |
| NO2 `cams_h1` | 0.011 | 0.728 | 0.792 | 0.834 |
| PM2.5 `cams_h1` | 0.009 | 0.614 | 0.662 | 0.775 |
| weather (`*_h1`) | 0 | 1.000 | 1.000 | 1.000 |

## 4. Rules

**Station panel.** EEA metadata: type *background*, area *urban*, both NO2
(pollutant code 8) and PM2.5 (6001) → 151 stations; overseas departments
excluded (15) → 136. Kept if, for both pollutants, at least 85 % of days in
history + validation and at least 75 % of days in validation have a valid daily
mean → **84 stations**. One sampling point per station and pollutant exists.

**Time.** EEA `Start` timestamps are start of hour in UTC+1 for every country;
UTC = `Start` − 1 h. Days are UTC days. CAMS and weather are in UTC.

**Daily means of observations.** Hours with EEA `Validity` ≤ 0 are excluded;
a daily mean needs at least 18 valid hours. Nothing is deleted or changed.

**Isolated-spike flag.** Neighbours: urban and suburban background stations
within 75 km (from all mainland French stations, not only the panel). A day is
flagged when at least 2 neighbours report, the robust z-score of
(station − neighbour median) exceeds 6 (centre and scale from pre-test days of
that station), and the value exceeds twice the highest neighbour. Regional
episodes, where neighbours are high too, are therefore never flagged.
Flagged days before the test year: NO2 19, PM2.5 43.

**CAMS.** Horizon h for target day D = run issued on D − h (00 UTC), lead day
h, h = 1–3; lead day 0 is not used. Daily mean over the 24 UTC hours of D,
computed with at least 18 hourly values.

**Weather.** `previous_dayN` at hour t comes from the latest 6-hourly ECMWF run
(00/06/12/18 UTC) initialised at or before t − 24·N h (checked against the
Open-Meteo Single Runs API). Lead N for day D therefore uses runs initialised
on day D − N only. Daily values need all 24 hours; precipitation is summed;
wind direction is the direction of the mean wind vector (circular mean).

## 5. Checks of earlier pitfalls

1. **Time labels (UTC+1 vs UTC, residual −1 h).** Confirmed: yearly EEA files
   start at label 00:00 for Germany (reports in UTC+1) and 01:00 for France,
   Portugal and Ireland (report in UTC), so labels are UTC+1 for all; −2 h is
   rejected. The NO2 morning peak sits one label later in winter than in summer,
   consistent with a fixed offset. Residual: after conversion, hourly
   observations agree best with CAMS one hour later (NO2 both seasons, PM2.5 in
   summer). Possible cause: CAMS-MOS is trained on EEA data with the
   uncorrected labels. Unresolved; CAMS is used as published. Effect on daily
   means: median 0.09 µg/m³ (NO2), 0.07 (PM2.5); 95th percentile 0.5 / 0.4.
2. **Station IDs and duplicate keys.** Did not apply. EEA files, metadata and
   CAMS use the same EoI code; one sampling point per station and pollutant;
   no duplicate station-hours or station-days; CAMS and EEA coordinates agree
   within 0.15 km.
3. **E1a/E2a overlap and gaps around the end of 2025; AirBase.** Did not apply.
   E1a ends 2025-12-31 23:00 UTC, E2a starts 2026-01-01 00:00 UTC, no hour in
   both; no gap in the monthly hour counts around the switch. No UTC day mixes
   the two sources. AirBase ends 2012-12-31 and is not used. E2a hours carry
   verification code 2 (preliminary verified) or 3 (not verified, 16 916 hours).
4. **Validity, units, negatives, minimum hours.** Only `Validity` 1 and −1 and
   only µg/m³ occur. Negative hourly values: 0.2 % (NO2), 0.5 % (PM2.5), never
   below −3.7; kept, negative daily means flagged. Minimum hours tested on
   pre-test days by removing blocks of hours from complete days: 18 hours keeps
   98.9 % of NO2 days with a median error of 0.81 µg/m³ (PM2.5 0.37); 12 hours
   keeps 99.5 % with 1.47 (0.72); 24 hours keeps 91.8 %.
5. **CAMS lead days.** Confirmed: leads 0–3 only (hours 0–95), so the benchmark
   covers horizons 1–3. For every row, target − issue = lead hour and the file's
   lead day matches. Missing issue dates (NO2 25, PM2.5 27): 2024-03-13 – 03-20,
   2024-04-21 – 04-23 (PM2.5 to 04-25), 2024-07-14 – 07-16, 2024-07-22,
   2025-05-02 – 05-03, 2025-06-26, 2026-06-14 – 06-20. Stations without any
   CAMS forecast: NO2 FR03014, FR09003, FR09404, FR24036; PM2.5 FR03014,
   FR03043. Other gaps come from the source: after a station first appears, in
   about 5 % of runs its rows are empty, about 6 % have only 1–17 hours, under
   3 % omit the station. Several stations enter CAMS only after June 2024
   (NO2 8, PM2.5 21). A day-shift check in notebook 03 confirms that each CAMS
   horizon correlates best with the observation of its own target day.
6. **Weather `previous_dayN`.** Meaning as in section 4 (verified). UTC
   alignment: requests use `timezone=GMT` and every file has a UTC offset of 0
   and every hour exactly once. Wind direction is averaged as a vector. HTTP 429
   is retried with waits up to 1 h; the download skips existing files, so a
   rerun resumes. All 504 files (84 stations × 6 half-years) checked: 56 series
   each, grid point 10 km from the station on median (max 26 km), under 0.2 %
   missing values. The source contains 261 hourly precipitation values of
   −0.1 mm (forecasts for 2026-10-26/27) and two radiation values down to
   −8 W/m²; kept.
7. **Station selection without the test year.** Selection uses coverage in
   history and validation only; exploration statistics are computed on the
   panel, not on all candidates; urban-background status comes from the
   metadata (three stations whose type or area differs between metadata rows
   are listed in notebook 01).
8. **Extremes and negative offsets.** Neighbours checked first (rule in
   section 4). Most days above a station's 99.9th percentile are regional
   episodes and are not flagged. Recurring isolated spikes before the test
   year: NO2 FR24033 (5), FR50060 (5), FR12052 (3); PM2.5 FR50060 (11),
   FR12052 (7), FR82010 (5), FR03080 (4). FR14033 and FR22054 read about
   1.5 µg/m³ below their neighbours at low PM2.5 concentrations (5th percentile
   −0.3/−0.4 vs about 1.1); documented, not flagged. 2026 data are preliminary.
9. **Leakage into foundation-model training data.** Not testable here; listed as
   a limitation.

## 6. Limitations

- 2026 observations are unverified and may be revised.
- The AI forecast systems may have seen EEA, CAMS or ECMWF data from the
  evaluation period during training; their test scores may be optimistic.
- CAMS covers horizons 1–3 only, and fewer days than the observations
  (missing runs, stations added late, incomplete days); comparisons with CAMS
  must use the days where it exists.
- Possible 1 h offset between CAMS and EEA hourly series (unresolved; small
  effect on daily means).
- Weather lead N may include the 18 UTC run of day D − N, which is published
  shortly after midnight of day D − N + 1.
- No boundary-layer height in the weather data (not available from the source).
- The spike flag only works where neighbours exist (79/84 stations for NO2,
  54/84 for PM2.5 have at least 2 within 75 km).
- EEA metadata altitude of FR50060 (451 m) disagrees with the terrain (about
  110 m); altitude is not used.

## 7. Decision log

Decisions on the research design (panel, sources, cleaning, time, cost) were
taken by the data lead on 2026-11-18 from options prepared on pre-test data.
Routine technical choices are marked *routine*.

| # | Decision | Why | Rejected alternative |
|---|---|---|---|
| 1 | One panel: urban background with both NO2 and PM2.5 | same stations in both files, comparable results | separate panel per pollutant (more NO2 series, less comparable) |
| 2 | Overseas departments excluded | outside the CAMS European domain; other climates and time zones | keep without CAMS |
| 3 | Coverage ≥ 85 % (history + validation) and ≥ 75 % (validation), both pollutants → 84 stations | coverage is bimodal; keeps nearly every reporting station | 95 % → 62 stations; 75 % → 86 stations |
| 4 | Stations without CAMS kept | other models can still be evaluated; CAMS comparison filtered at evaluation | drop them (79 stations) |
| 5 | Weather: 8 variables, leads 1–7 | main drivers of NO2/PM2.5; already downloaded | more variables (about 1 day of extra download per 2–3 variables) |
| 6 | CAMS horizons 1–3; lead day 0 unused | same information timing as the other models | lead day 0 as horizon 1 (uses target-day information) |
| 7 | AirBase not used | ends in 2012 | – |
| 8 | UTC days, EEA labels − 1 h | all sources on the same 24 hours; no 23/25-hour days | local French days |
| 9 | CAMS labels as published; 1 h offset unresolved | follows documentation; effect about 0.1 µg/m³ | shift CAMS by 1 h |
| 10 | Hours with EEA Validity ≤ 0 excluded | declared invalid by the provider | include them |
| 11 | Daily mean needs ≥ 18 valid hours | 98.9 % of days kept, error 0.8 µg/m³ (NO2) | 12 h (twice the error), 24 h (−7 % days) |
| 12 | Negative values kept, `flag_negative` | instrument noise near zero; no bias | set to 0 |
| 13 | Neighbour-based `flag_isolated_spike` | regional episodes never flagged | station 99.9th percentile (flags real episodes); no flag |
| 14 | FR14033/FR22054 low PM2.5 readings documented only | evidence too weak to change or flag data | flag or correct the stations |
| 15 | CAMS daily mean ≥ 18 hours; weather needs 24 hours | consistent with observations; weather is complete or missing | 12 hours for CAMS (recovers about 6 % of CAMS days, larger error) |
| 16 | 2026 E2a data kept, `is_preliminary` | full 12-month test year | test only on Nov–Dec 2025 |
| 17 | Negative weather values (precipitation −0.1 mm, radiation ≥ −8 W/m²) kept | source values; effect a few tenths of a mm | set to 0 |
| 18 | Free Open-Meteo tier, single download, 84 stations | no cost; download resumes after the daily limit | paid API plan; splitting the download among team members; fewer stations |
| 19 | EDA scope: data quality + one descriptive summary for the slide | modelling EDA belongs to the model leads | full modelling EDA in the data pipeline |
| 20 | *routine*: shared code in `common.py`; monthly CAMS and half-year weather requests; raw files cached per request and skipped if present | resumable, idempotent downloads | – |
| 21 | *routine*: HTTP 429/5xx retried with growing waits (up to 1 h); the server's reason is logged | survives rate limits | – |

## 8. SHA-256 of the final files

```
fe131facd5bffe6632cb2083f965490bdf49de224990436834b808bda5136452  data/processed/no2_daily.parquet
7a28ecf2da3bc1135b10fdf7b95f983b2a95d83994502f5a98a2a2d35ff8e481  data/processed/pm25_daily.parquet
7d41d0c134c41db31624470530934c1c526ce44c4ff4c8bbff54f2bfcba7b8b6  data/processed/stations.csv
```

Two consecutive runs of the three notebooks produced the same hashes, and the
second run downloaded nothing.
