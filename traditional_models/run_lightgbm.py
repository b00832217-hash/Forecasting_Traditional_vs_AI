"""Train and evaluate weather LightGBM with Marjorie's validation-only protocol."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

HISTORY = pd.Timestamp('2024-03-14')
FIRST = pd.Timestamp('2025-06-30')
FIT_END = pd.Timestamp('2025-06-29')
END = pd.Timestamp('2025-10-31')
INNER_ORIGIN = pd.Timestamp('2025-06-01')
SEED = 42
LAG_OFFSETS = (0, 1, 2, 3, 7, 14, 21, 27)
ROLL_WINDOWS = (3, 7, 14, 28)
CONFIGS = {
    'baseline': dict(learning_rate=.06, num_leaves=23, max_depth=6,
                     min_data_in_leaf=120, feature_fraction=1.0, lambda_l1=0.,
                     lambda_l2=1., rounds=110),
    'regularized': dict(learning_rate=.045, num_leaves=15, max_depth=5,
                        min_data_in_leaf=240, feature_fraction=.85, lambda_l1=.15,
                        lambda_l2=4., rounds=150),
}
FILES = {'NO2': 'no2_daily.parquet', 'PM2.5': 'pm25_daily.parquet'}
KEY = ['pollutant', 'station', 'origin', 'horizon', 'target_date']


def feature_frame(ctx, station_type):
    """Rows are lead-major, then station-major, in the exact ctx.stations order."""
    from evalkit.leakage import assert_min_lag

    mask = ctx.dates >= HISTORY
    obs = ctx.obs[mask][-28:]
    n_station, n_lead = len(ctx.stations), len(ctx.horizons)
    if ctx.dates[-1] != ctx.origin or not ctx.future_dates.equals(
            ctx.origin + pd.to_timedelta(ctx.horizons, unit='D')):
        raise ValueError('Context date/lead alignment failed.')
    if len(ctx.weather_names) != 11 or ctx.future_weather.shape != (n_lead, n_station, 11):
        raise ValueError('Expected all 11 weather columns in harness order.')
    for lead in ctx.horizons:
        assert_min_lag([int(lead) + k for k in LAG_OFFSETS], int(lead))
        for days in ROLL_WINDOWS:
            assert_min_lag(list(range(int(lead), int(lead) + days)), int(lead))

    columns = {'lead': np.repeat(ctx.horizons, n_station),
               'station': pd.Categorical(np.tile(ctx.stations, n_lead), dtype=station_type)}
    if pd.isna(columns['station']).any():
        raise ValueError('Encountered a station outside the fitted vocabulary.')
    for k in LAG_OFFSETS:
        v = obs[-1-k] if len(obs) > k else np.full(n_station, np.nan)
        columns[f'origin_minus_{k}'] = np.tile(v, n_lead)
    for days in ROLL_WINDOWS:
        tail = obs[-days:]
        n = np.isfinite(tail).sum(axis=0)
        total = np.where(np.isfinite(tail), tail, 0.).sum(axis=0)
        mean = np.divide(total, n, out=np.full(n_station, np.nan), where=n > 0)
        squared = np.where(np.isfinite(tail), (tail - mean) ** 2, 0.).sum(axis=0)
        std = np.sqrt(np.divide(squared, n, out=np.full(n_station, np.nan), where=n >= 2))
        for label, value in [('mean', mean), ('sd', std), ('count', n)]:
            columns[f'{label}_{days}d'] = np.tile(value, n_lead)
    for i, name in enumerate(ctx.weather_names):
        columns[f'weather_{name}'] = ctx.future_weather[:, :, i].reshape(-1)
    for i, name in enumerate(ctx.calendar_names):
        columns[f'calendar_{name}'] = np.repeat(ctx.future_calendar[:, i], n_station)
    return pd.DataFrame(columns).replace([np.inf, -np.inf], np.nan)


def make_examples(panel, station_type):
    frames, targets, origins, dates = [], [], [], []
    train = panel.truncate(FIT_END)
    for origin in pd.date_range(HISTORY, FIT_END - pd.Timedelta(days=1)):
        ctx = train.context(origin)
        frames.append(feature_frame(ctx, station_type))
        target_idx = train.dates.get_indexer(ctx.future_dates)
        targets.append(train.obs[target_idx].reshape(-1))
        dates.append(np.repeat(ctx.future_dates.to_numpy(), len(ctx.stations)))
        origins.append(np.repeat(origin.to_datetime64(), len(ctx.stations)*len(ctx.horizons)))
    x, y = pd.concat(frames, ignore_index=True), np.concatenate(targets)
    issued, target_dates = np.concatenate(origins), np.concatenate(dates)
    valid = np.isfinite(y)
    assert (target_dates > issued).all() and (target_dates <= FIT_END.to_datetime64()).all()
    return x.loc[valid].reset_index(drop=True), y[valid], issued[valid], target_dates[valid], int((~valid).sum())


def fit_models(x, y, config, levels, threads):
    import lightgbm as lgb

    options = {k: v for k, v in config.items() if k != 'rounds'}
    options.update(objective='quantile', verbosity=-1, seed=SEED, num_threads=threads,
                   deterministic=True, force_col_wise=True, feature_pre_filter=False)
    ds = lgb.Dataset(x, label=y, categorical_feature=['station'], free_raw_data=True)
    result = []
    for q in levels:
        result.append(lgb.train(dict(options, alpha=float(q)), ds,
                                num_boost_round=config['rounds']))
    return result


def predict_matrix(models, x):
    return np.column_stack([m.predict(x, num_threads=1) for m in models])


def choose_config(x, y, origins, dates, threads, pollutant):
    levels = np.array([.1, .5, .9])
    inner_fit = dates < INNER_ORIGIN.to_datetime64()
    inner_eval = origins >= INNER_ORIGIN.to_datetime64()
    assert not (inner_fit & inner_eval).any()
    records = []
    for name, config in CONFIGS.items():
        start = perf_counter()
        fitted = fit_models(x.loc[inner_fit], y[inner_fit], config, levels, threads)
        pred = np.sort(predict_matrix(fitted, x.loc[inner_eval]), axis=1)
        error = y[inner_eval, None] - pred
        pinball = np.maximum(levels * error, (levels - 1) * error).mean()
        records.append(dict(pollutant=pollutant, config=name, mean_pinball=float(pinball),
                            median_mae=float(np.abs(error[:, 1]).mean()),
                            rows_fit=int(inner_fit.sum()), rows_evaluated=int(inner_eval.sum()),
                            seconds=perf_counter()-start))
        print(pollutant, name, 'internal June pinball', round(float(pinball), 5), flush=True)
    return min(records, key=lambda r: r['mean_pinball'])['config'], records


def validate_grid(frame, panels):
    from evalkit import make_origins, qcol, DEFAULT_LEVELS, validate_forecast_frame

    problems = validate_forecast_frame(frame, allow_point_only=False)
    if problems:
        raise ValueError('; '.join(problems))
    expected = []
    for label, panel in panels.items():
        origins = make_origins(panel, 'validation', step=3)
        assert origins.equals(pd.date_range(FIRST, periods=41, freq='3D'))
        for origin in origins:
            ctx = panel.context(origin)
            expected.extend((label, station, origin, h, d) for station in panel.stations
                            for h, d in zip(ctx.horizons, ctx.future_dates))
    assert len(frame) == 47_376 and frame.model.eq('lightgbm').all() and frame.variant.eq('weather').all()
    expected_index = pd.MultiIndex.from_tuples(expected, names=KEY).sort_values()
    assert expected_index.equals(pd.MultiIndex.from_frame(frame[KEY]).sort_values())
    assert frame.target_date.between(FIRST + pd.Timedelta(days=1), END).all()
    assert np.isfinite(frame[['point', *map(qcol, DEFAULT_LEVELS)]].to_numpy()).all()
    np.testing.assert_array_equal(frame.point, frame[qcol(.5)])


def bounded_check_real(project):
    """Execute the original script with date pushdown on its otherwise unfiltered reads."""
    reader = pd.read_parquet

    def bounded(path, *args, **kwargs):
        if kwargs.get('filters') is not None:
            raise ValueError('Unexpected filter on the supplied check_real.py')
        return reader(path, *args, **dict(kwargs, filters=[('date', '<=', END)]))

    old = Path.cwd()
    try:
        os.chdir(project)
        with patch.object(pd, 'read_parquet', bounded):
            runpy.run_path(str(project/'check_real.py'), run_name='__main__')
    finally:
        os.chdir(old)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--project', type=Path, required=True, help='Original evaluation_lead directory')
    args.add_argument('--out', type=Path, required=True)
    args.add_argument('--threads', type=int, default=4)
    args.add_argument('--split', choices=['validation'], default='validation')
    args.add_argument('--check-real-only', action='store_true')
    opt = args.parse_args()
    if opt.threads < 1:
        args.error('Use at least one training thread.')
    project, out = opt.project.resolve(), opt.out.resolve()
    if not (project/'evalkit'/'__init__.py').is_file():
        args.error('--project must point to Marjorie’s original evaluation_lead folder.')
    sys.path.insert(0, str(project))
    from evalkit import DEFAULT_LEVELS, Forecaster, ForecastResult, Panel, SeasonalNaive, run_backtest
    from evalkit.leakage import check_no_peeking, check_validation_run_blind_to_test
    from evalkit.metrics import aggregate, common_sample, relative_mae, score_rows

    if opt.check_real_only:
        bounded_check_real(project)
        return
    import lightgbm
    import pyarrow
    from platform import python_version

    class WeatherLightGBM(Forecaster):
        name, variant = 'lightgbm', 'weather'

        def __init__(self, models, vocabulary, weather, calendar):
            self.models, self.vocabulary = models, vocabulary
            self.weather, self.calendar = weather, calendar
            self.crossing_rows = 0

        def forecast(self, ctx):
            if tuple(ctx.weather_names) != self.weather or tuple(ctx.calendar_names) != self.calendar:
                raise ValueError('Feature names or order changed since fitting.')
            matrix = predict_matrix(self.models, feature_frame(ctx, self.vocabulary))
            self.crossing_rows += int((np.diff(matrix, axis=1) < 0).any(axis=1).sum())
            quantiles = matrix.reshape(len(ctx.horizons), len(ctx.stations), len(self.models))
            return ForecastResult(np.asarray(DEFAULT_LEVELS), quantiles.transpose(1, 0, 2))

    out.mkdir(exist_ok=True, parents=True)
    panels, forecasts, tuning, runs, baseline = {}, [], [], {}, []
    begin = perf_counter()
    for label, name in FILES.items():
        print(f'Loading official validation data for {label}', flush=True)
        frame = pd.read_parquet(project/'data'/name, filters=[('date', '<=', END)])
        assert frame.date.max() == END and not frame.duplicated(['date', 'station']).any()
        panel = Panel(frame)
        assert panel.pollutant == label and len(panel.stations) == 84
        assert panel.dates.equals(pd.date_range(panel.dates[0], END))
        check_validation_run_blind_to_test(panel)
        panels[label] = panel
        vocabulary = pd.CategoricalDtype(categories=panel.stations)
        prep = perf_counter()
        x, y, origins, dates, dropped = make_examples(panel, vocabulary)
        prep_seconds = perf_counter() - prep
        winner, records = choose_config(x, y, origins, dates, opt.threads, label)
        tuning.extend(records)
        start = perf_counter()
        fitted = fit_models(x, y, CONFIGS[winner], DEFAULT_LEVELS, opt.threads)
        elapsed_fit = perf_counter() - start
        def factory(_):
            return WeatherLightGBM(fitted, vocabulary, panel.weather_names, panel.calendar_names)

        check_no_peeking(factory, frame, [pd.Timestamp('2025-09-01')])
        # Also audit that the complete training feature matrix and labels are invariant
        # to poisoned observations strictly after the training cutoff.
        poisoned = frame.copy()
        poisoned.loc[poisoned.date.gt(FIT_END), 'obs'] = 99999
        alt_x, alt_y, alt_origins, alt_dates, _ = make_examples(Panel(poisoned), vocabulary)
        pd.testing.assert_frame_equal(x, alt_x)
        for original, altered in [(y, alt_y), (origins, alt_origins), (dates, alt_dates)]:
            np.testing.assert_array_equal(original, altered)
        model = factory(panel)
        start = perf_counter()
        forecast = run_backtest(model, panel, 'validation', step=3, progress=True)
        elapsed_forecast = perf_counter() - start
        forecasts.append(forecast)
        baseline.append(run_backtest(SeasonalNaive(), panel, 'validation', step=3))
        runs[label] = dict(config=winner, config_values=CONFIGS[winner], feature_names=list(x.columns),
                           weather_names=list(panel.weather_names), training_rows=len(y),
                           missing_labels_dropped=dropped, training_missing_weather=int(
                               x.filter(like='weather_').isna().sum().sum()),
                           feature_seconds=prep_seconds, final_fit_seconds=elapsed_fit,
                           forecast_seconds=elapsed_forecast, crossing_rows=model.crossing_rows,
                           boosting_iterations=[b.current_iteration() for b in fitted])
        print(f'{label}: {len(y):,} examples, fit {elapsed_fit:.2f}s, '
              f'41 origins {elapsed_forecast:.2f}s', flush=True)
    result = pd.concat(forecasts, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    validate_grid(result, panels)
    submitted = out/'lightgbm_weather_validation.parquet'
    result.to_parquet(submitted, index=False)
    reloaded = pd.read_parquet(submitted)
    validate_grid(reloaded, panels)
    pd.testing.assert_frame_equal(result, reloaded)
    (out/'lightgbm_validation.parquet').write_bytes(submitted.read_bytes())
    model_rows = score_rows(reloaded, panels, 'validation')
    benchmark = 'seasonal_naive'
    reference_rows = score_rows(pd.concat(baseline, ignore_index=True), panels, 'validation')
    paired = common_sample(pd.concat([model_rows, reference_rows], ignore_index=True),
                           ['lightgbm:weather', benchmark])
    metric_parts = []
    for scope, by in [('overall', ['label', 'pollutant']), ('horizon', ['label', 'pollutant', 'horizon'])]:
        model_scores = aggregate(model_rows, by=by)
        rel = relative_mae(paired, benchmark, by=by)
        reference = aggregate(paired, by=by).loc[lambda d: d.label.eq(benchmark)]
        model_scores = model_scores.merge(rel[[*by, 'rel_mae']], on=by, how='left')
        reference = reference[[*[k for k in by if k != 'label'], 'mae', 'n_obs']].rename(
            columns={'mae': 'seasonal_naive_mae_on_common_sample', 'n_obs': 'common_sample_n'})
        model_scores = model_scores.merge(reference, on=[k for k in by if k != 'label'])
        metric_parts.append(model_scores.assign(scope=scope))
    metrics = pd.concat(metric_parts, ignore_index=True)
    metrics.to_csv(out/'lightgbm_metrics.csv', index=False)
    pd.DataFrame(tuning).to_csv(out/'tuning_metrics.csv', index=False)
    summary = {'python': python_version(), 'lightgbm': lightgbm.__version__, 'pandas': pd.__version__,
               'numpy': np.__version__, 'pyarrow': pyarrow.__version__, 'threads': opt.threads,
               'seed': SEED, 'training_cutoff': str(FIT_END.date()), 'rows': len(result),
               'elapsed_seconds': perf_counter()-begin, 'checks': 'passed', 'pollutants': runs}
    (out/'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(metrics.loc[metrics.scope.eq('overall')].round(4).to_string(index=False), flush=True)
    print(f'OK: {len(result):,} rows, official validation checks passed. {submitted}', flush=True)


if __name__ == '__main__':
    main()
