# Forecasting NO2 and PM2.5 in France: AI forecast systems vs traditional methods

Course project, "Forecasting and predictive analytics" (topic 21, evaluation of
AI forecast systems). AI forecast systems (Timestral, Chronos-2, t0-gamma) are
compared with seasonal naive, SARIMAX and LightGBM forecasts of daily NO2 and
PM2.5 at French urban-background stations, for horizons 1–7 days. The CAMS
air-quality forecast is the external benchmark (horizons 1–3).

This repository currently contains the **data pipeline**. `models/`,
`evaluation/`, `report/` and `slides/` are still empty.

## Prerequisites

- Python 3.12 and an internet connection (about 1.3 GB of raw data).
- A personal ECMWF account with access to the **Atmosphere Data Store (ADS)**:
  1. Log in at <https://ads.atmosphere.copernicus.eu> and accept the licence of
     the dataset *CAMS European air quality forecasts optimised at observation
     sites* (CC-BY-4.0, "Download" tab).
  2. Put your personal access token in `~/.cdsapirc` (see
     <https://ads.atmosphere.copernicus.eu/how-to-api>). The notebooks set the
     ADS endpoint themselves and only read the key through `cdsapi`; never
     commit this file.
- No account is needed for the EEA download service or for Open-Meteo. The
  Open-Meteo free tier is for non-commercial use and is rate-limited
  (600 calls/minute, 5 000/hour, 10 000/day; a request with many variables or
  a long period counts as several calls). The weather download needs about
  32 000 such calls, so it takes about 3–4 days on a fresh allowance. It
  resumes where it stopped when the notebook is rerun.

```bash
python3.12 -m venv .venv            # or: uv venv --python 3.12 .venv
.venv/bin/pip install -r requirements.txt
```

## Running the pipeline

Run the notebooks in order from `notebooks/01_data_pipeline/` (Jupyter, or
headless as below). Each step skips files that already exist, so an
interrupted run can simply be restarted.

```bash
cd notebooks/01_data_pipeline
for nb in 01_explore_observations 02_download_forecasts 03_merge; do
  ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
```

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_explore_observations` | EEA metadata and hourly data; exploration of pre-test data; station selection, daily-mean rule, flags | `data/interim/station_panel.csv`, `neighbours.csv` |
| `02_download_forecasts` | CAMS (ADS) and Open-Meteo Previous Runs (ECMWF IFS 0.25°) downloads; lead checks; daily means per lead | `data/interim/cams_daily_*.parquet`, `weather_daily.parquet` |
| `03_merge` | daily observations and flags, merge, calendar features, assertions, data summary, hashes | `data/processed/no2_daily.parquet`, `pm25_daily.parquet`, `stations.csv`, `seasonal_cycle.png` |

`notebooks/01_data_pipeline/common.py` holds the shared settings (paths,
`DATA_CUTOFF = 2026-11-16`, windows, thresholds) and helpers.

## Data

All sources, rules, file schemas, known issues, the decision log and the
SHA-256 hashes of the final files are in [`DATA.md`](DATA.md). Data files are
not committed (`.gitignore`).

Windows: HISTORY 2024-03-14 – 2025-06-30, VALIDATION 2025-07-01 – 2025-10-31,
TEST 2025-11-01 – 2026-10-31. The test year is not used for any decision about
station selection, cleaning or modelling rules.
