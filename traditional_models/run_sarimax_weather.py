"""Run the weather-informed fixed-parameter SARIMAX on validation or an authorized final test."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, process_time
import warnings
import json

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from evalkit import (DEFAULT_LEVELS, ForecastResult, Forecaster, Panel, make_origins,
                     qcol, run_backtest, validate_forecast_frame)
from evalkit.config import WEATHER_BASE_VARS, WINDOWS
from evalkit.leakage import (check_no_peeking, check_scale_history_only,
                             check_validation_run_blind_to_test)
from evalkit.metrics import aggregate, common_sample, score_rows

START = pd.Timestamp('2024-03-14')
PANEL_START = pd.Timestamp(WINDOWS['pre_history'][0])


@dataclass(frozen=True)
class Schedule:
    split: str
    start: pd.Timestamp
    end: pd.Timestamp

    @classmethod
    def from_split(cls, split):
        return cls(split, *map(pd.Timestamp, WINDOWS[split]))

    @property
    def first(self):
        return self.start - pd.Timedelta(days=1)

    @property
    def fit_end(self):
        return self.first - pd.Timedelta(days=1)

    @property
    def origins(self):
        return pd.date_range(self.first, self.end - pd.Timedelta(days=1), freq='3D')


FEATURES = tuple(v for v in WEATHER_BASE_VARS if v != 'wd_mean') + ('wd_sin', 'wd_cos')
# Fixed starting values in source units, in FEATURES order. Only used until
# the first finite value for that station and feature becomes available.
DEFAULT_WEATHER = dict(zip(FEATURES, [15, 10, 20, 70, 0, 1013, 50, 150, 10, 0, 0]))
LEVELS = np.asarray(DEFAULT_LEVELS)
Z = norm.ppf(LEVELS)
KEYS = ['pollutant', 'station', 'origin', 'horizon', 'target_date']
VARIANT = 'weather_fixed_params_bias_corrected'


def historical_exog(raw):
    """Fill from earlier dates of the same station; no backward fill."""
    return raw.replace([np.inf, -np.inf], np.nan).ffill().fillna(DEFAULT_WEATHER)


def future_exog(raw, last_past):
    """Fill each missing lead independently from the last available past row."""
    return raw.replace([np.inf, -np.inf], np.nan).fillna(last_past)


def build_model(y, x, order=(1, 0, 1), seasonal=(1, 0, 0, 7), constrained=False):
    return SARIMAX(y, exog=x, order=order, seasonal_order=seasonal, trend='c',
                   enforce_stationarity=constrained, enforce_invertibility=constrained)


FIT_POLICY = (
    ('original_lbfgs', (1, 0, 1), (1, 0, 0, 7), False, 200),
    ('constrained_lbfgs', (1, 0, 1), (1, 0, 0, 7), True, 400),
    ('seasonal_ar_fallback', (1, 0, 0), (1, 0, 0, 7), True, 400),
)


def fit_station(y, x, pollutant, station):
    valid = y.notna()
    design = np.column_stack([np.ones(valid.sum()), x.loc[valid]])
    info = {'pollutant': pollutant, 'station': str(station), 'days': len(y),
            'missing_obs': int((~valid).sum()), 'obs_sd': float(y.std()),
            'design_rank': int(np.linalg.matrix_rank(design)),
            'design_condition': float(np.linalg.cond(design))}
    attempts = []
    for label, order, seasonal, constrained, maxiter in FIT_POLICY:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                result = build_model(y, x, order, seasonal, constrained).fit(
                    method='lbfgs', disp=False, maxiter=maxiter)
            ret = result.mle_retvals
            finite = bool(np.isfinite(result.params).all() and np.isfinite(result.llf))
            accepted = finite and bool(ret.get('converged'))
            attempts.append({'method': label, 'accepted': accepted, 'finite': finite,
                             'warnflag': int(ret.get('warnflag', -1)),
                             'iterations': int(ret.get('iterations', -1)),
                             'gradient_max': float(np.max(np.abs(ret.get('gopt', [np.nan])))),
                             'llf': float(result.llf),
                             'warnings': sorted({w.category.__name__ for w in caught})})
            if accepted:
                return result, dict(info, selected=label, attempts=attempts)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            attempts.append({'method': label, 'accepted': False, 'error': str(exc)})
    # Deterministic Gaussian weather regression, represented as a state-space model.
    beta = np.linalg.lstsq(design, y.loc[valid].to_numpy(), rcond=None)[0]
    residual = y.loc[valid].to_numpy() - design @ beta
    variance = max(float(np.mean(residual ** 2)), 1e-8)
    regression = build_model(y, x, (0, 0, 0), (0, 0, 0, 0))
    params = pd.Series(dict(zip(['intercept', *x.columns, 'sigma2'], [*beta, variance])))
    result = regression.filter(params.loc[regression.param_names].to_numpy())
    return result, dict(info, selected='gaussian_weather_regression', attempts=attempts)


class WeatherSARIMAX(Forecaster):
    name = 'sarimax'
    variant = VARIANT

    def __init__(self, schedule=None):
        self.schedule = schedule or Schedule.from_split("validation")
        self.previous_origin = None
        self.identity = None
        self.results = []
        self.scaling = []
        self.fit_diagnostics = []
        self.cpu_seconds = []
        self.failed = False

    def forecast(self, ctx):
        started = process_time()
        origin = pd.Timestamp(ctx.origin)
        identity = (ctx.pollutant, tuple(ctx.stations))
        dates = pd.DatetimeIndex(ctx.dates)
        leads = np.asarray(ctx.horizons)
        s = len(ctx.stations)
        if self.failed:
            raise RuntimeError('Start a fresh run after a failed state update.')
        if not self.schedule.first <= origin < self.schedule.end:
            raise ValueError('Origin outside the selected split.')
        if self.previous_origin is not None and (
                origin <= self.previous_origin or identity != self.identity):
            raise ValueError('Expected increasing origins for the same pollutant and station order.')
        if (START not in dates or not dates.equals(pd.date_range(dates[0], origin))
                or ctx.obs.shape != (len(dates), s)):
            raise ValueError('Observation dates and axes must match the daily context.')
        if (not 1 <= len(leads) <= 7 or not np.array_equal(leads, np.arange(1, len(leads)+1))
                or not ctx.future_dates.equals(origin + pd.to_timedelta(leads, unit='D'))
                or ctx.future_dates[-1] > self.schedule.end):
            raise ValueError('Forecast dates or leads disagree with the validation context.')
        if (tuple(ctx.weather_names) != FEATURES
                or ctx.past_weather.shape != (len(dates), s, len(FEATURES))
                or ctx.future_weather.shape != (len(leads), s, len(FEATURES))):
            raise ValueError('Weather feature order or array dimensions are invalid.')

        self.failed = True
        start = dates.get_loc(START)
        dates = pd.date_range(START, origin, freq='D')
        cutoff = self.schedule.fit_end if self.previous_origin is None else self.previous_origin
        update = dates > cutoff
        training = dates <= self.schedule.fit_end
        quantiles = np.empty((s, len(leads), len(LEVELS)))
        for i, station in enumerate(ctx.stations):
            y = pd.Series(ctx.obs[start:, i], index=dates, name='obs')
            raw = pd.DataFrame(ctx.past_weather[start:, i, :], index=dates, columns=FEATURES,
                               dtype=float)
            x = historical_exog(raw)
            if self.previous_origin is None:
                y_train, x_train = y.loc[training], x.loc[training]
                if y_train.count() < 30:
                    raise ValueError(f'{ctx.pollutant} {station}: fewer than 30 training observations')
                center = x_train.mean()
                scale = x_train.std(ddof=0).replace(0, 1)
                self.scaling.append((center, scale))
                result, diagnostic = fit_station(y_train, (x_train - center) / scale,
                                                 ctx.pollutant, station)
                self.fit_diagnostics.append(diagnostic)
                self.results.append(result)
            center, scale = self.scaling[i]
            result = self.results[i].extend(y.loc[update], exog=(x.loc[update] - center) / scale)
            raw_future = pd.DataFrame(ctx.future_weather[:, i, :], index=ctx.future_dates,
                                      columns=FEATURES, dtype=float)
            x_future = (future_exog(raw_future, x.iloc[-1]) - center) / scale
            prediction = result.get_forecast(steps=len(leads), exog=x_future)
            if not prediction.predicted_mean.index.equals(ctx.future_dates):
                raise RuntimeError('Predicted dates disagree with the evaluation calendar.')
            mean, sd = np.asarray(prediction.predicted_mean), np.asarray(prediction.se_mean)
            if not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd < 0).any():
                raise RuntimeError(f'{ctx.pollutant} {station} {origin.date()}: invalid forecast')
            quantiles[i] = mean[:, None] + sd[:, None] * Z
            self.results[i] = result
        self.previous_origin, self.identity = origin, identity
        self.failed = False
        self.cpu_seconds.append(process_time() - started)
        return ForecastResult(LEVELS, quantiles)


def verify_alignment_and_audit(frame, panel, schedule):
    """Independently derive all past and issued future exogenous rows from raw keys."""
    keys = pd.MultiIndex.from_product([panel.dates, panel.stations], names=['date', 'station'])
    raw = frame.set_index(['date', 'station']).reindex(keys)

    def raw_weather(h):
        direction = np.deg2rad(raw[f'wd_mean_h{h}'].to_numpy(float))
        columns = [raw[f'{name}_h{h}'].to_numpy(float) for name in FEATURES[:-2]]
        return np.stack([*columns, np.sin(direction), np.cos(direction)], axis=-1).reshape(
            len(panel.dates), len(panel.stations), len(FEATURES))

    weather = {h: raw_weather(h) for h in range(1, 8)}
    historical = weather[1]
    np.testing.assert_allclose(panel.obs, raw['obs'].to_numpy(float).reshape(panel.obs.shape),
                               equal_nan=True)
    future_counts = np.zeros((7, len(FEATURES)), dtype=int)
    future_totals = np.zeros(7, dtype=int)
    for origin in schedule.origins:
        ctx = panel.context(origin)
        assert tuple(ctx.weather_names) == FEATURES and ctx.stations == panel.stations
        assert ctx.dates.equals(pd.date_range(PANEL_START, origin))
        assert ctx.future_dates.equals(origin + pd.to_timedelta(ctx.horizons, unit='D'))
        np.testing.assert_allclose(ctx.past_weather, historical[:len(ctx.dates)],
                                   rtol=1e-6, atol=1e-6, equal_nan=True)
        for i, (h, date) in enumerate(zip(ctx.horizons, ctx.future_dates)):
            expected = weather[h][panel.dates.get_loc(date)]
            np.testing.assert_allclose(ctx.future_weather[i], expected,
                                       rtol=1e-6, atol=1e-6, equal_nan=True)
            future_counts[h-1] += (~np.isfinite(expected)).sum(axis=0)
            future_totals[h-1] += len(ctx.stations)
    train = historical[(panel.dates >= START) & (panel.dates <= schedule.fit_end)]
    later = historical[(panel.dates > schedule.fit_end) & (panel.dates <= schedule.origins[-1])]
    rows = []
    for scope, array in [('initial fit', train), ('state updates', later)]:
        for i, feature in enumerate(FEATURES):
            rows.append((panel.pollutant, scope, feature, int((~np.isfinite(array[..., i])).sum()),
                         array.shape[0] * array.shape[1]))
    for h in range(1, 8):
        for i, feature in enumerate(FEATURES):
            rows.append((panel.pollutant, f'future lead {h}', feature,
                         int(future_counts[h-1, i]), int(future_totals[h-1])))
    return rows


def checks(frame, panel, schedule):
    check_scale_history_only(frame)
    check_validation_run_blind_to_test(panel)
    sample = panel.subset(panel.stations[:1])
    check_no_peeking(lambda _: WeatherSARIMAX(), frame.loc[frame.station.isin(sample.stations)],
                     [schedule.origins[1]])
    first, second = [sample.context(o) for o in schedule.origins[:2]]
    past, future, obs = second.past_weather.copy(), second.future_weather.copy(), second.obs.copy()
    past[-2, 0, 0] = np.nan
    future[1, 0, 0] = np.nan
    obs[-2, 0] = np.nan
    second = replace(second, past_weather=past, future_weather=future, obs=obs)
    model = WeatherSARIMAX()
    model.forecast(first)
    frozen = model.results[0].params.copy()
    rolled = model.forecast(second)
    np.testing.assert_array_equal(model.results[0].params, frozen)
    assert model.previous_origin == second.origin
    np.testing.assert_allclose(rolled.quantiles, WeatherSARIMAX().forecast(second).quantiles,
                               atol=1e-6, rtol=1e-6)
    center, scale = model.scaling[0]
    offset = second.dates.get_loc(START)
    y = pd.Series(obs[offset:, 0], index=second.dates[offset:], name='obs').asfreq('D')
    raw = pd.DataFrame(past[offset:, 0], index=y.index, columns=FEATURES, dtype=float)
    filled = historical_exog(raw)
    assert filled.iloc[-2, 0] == filled.iloc[-3, 0]
    raw_future = pd.DataFrame(future[:, 0], index=second.future_dates, columns=FEATURES, dtype=float)
    filled_future = future_exog(raw_future, filled.iloc[-1])
    assert filled_future.iloc[1, 0] == filled.iloc[-1, 0]
    spec = model.results[0].model
    ref = spec.clone(y, exog=(filled - center) / scale).filter(frozen)
    pred = ref.get_forecast(steps=len(second.horizons), exog=(filled_future - center) / scale)
    expected = np.asarray(pred.predicted_mean)[:, None] + np.asarray(pred.se_mean)[:, None] * Z
    np.testing.assert_allclose(rolled.quantiles[0], expected, atol=1e-6, rtol=1e-6)
    # A weather perturbation must change the forecast, without changing fitted parameters.
    altered = future.copy()
    altered[0, 0, :] = np.asarray(filled_future.iloc[0]) + np.asarray(scale) * 2
    control = WeatherSARIMAX()
    control.forecast(first)
    changed = control.forecast(replace(second, future_weather=altered))
    np.testing.assert_array_equal(control.results[0].params, frozen)
    if np.allclose(changed.quantiles, rolled.quantiles):
        raise AssertionError('Forecast did not respond to changed issued weather.')
    changed_obs, changed_past = second.obs.copy(), second.past_weather.copy()
    after_fit = second.dates > schedule.fit_end
    changed_obs[after_fit] = 500
    changed_past[after_fit] = 500
    probe = WeatherSARIMAX()
    probe.forecast(replace(second, obs=changed_obs, past_weather=changed_past))
    np.testing.assert_array_equal(probe.results[0].params, frozen)
    for actual, expected_scale in zip(probe.scaling[0], (center, scale)):
        pd.testing.assert_series_equal(actual, expected_scale)
    try:
        model.forecast(first)
    except ValueError:
        pass
    else:
        raise AssertionError('Backward origin accepted.')
    print(f'{panel.pollutant}: no-peeking, frozen-state, gap and weather sensitivity checks passed.')


def run_group(panel, schedule, final, log_path, progress=False):
    model = WeatherSARIMAX(schedule)
    with threadpool_limits(limits=1):
        forecasts = run_backtest(model, panel, schedule.split, step=3, final=final,
                                 log_path=str(log_path), progress=progress)
    return forecasts, model.fit_diagnostics, model.cpu_seconds


def validate(forecasts, panels, schedule):
    problems = validate_forecast_frame(forecasts, allow_point_only=False)
    if problems:
        raise ValueError('; '.join(problems))
    assert forecasts['model'].eq('sarimax').all() and forecasts['variant'].eq(VARIANT).all()
    expected = []
    for label, panel in panels.items():
        for o in schedule.origins:
            ctx = panel.context(o)
            expected.extend((label, s, o, h, d) for s in panel.stations
                            for h, d in zip(ctx.horizons, ctx.future_dates))
    expected = pd.MultiIndex.from_tuples(expected, names=KEYS).sort_values()
    actual = pd.MultiIndex.from_frame(forecasts[KEYS]).sort_values()
    assert expected.equals(actual)
    assert len(forecasts) == (47_376 if schedule.split == 'validation' else 142_296)
    assert forecasts.target_date.between(schedule.start, schedule.end).all()
    q_columns = [qcol(level) for level in LEVELS]
    assert np.isfinite(forecasts[['point', *q_columns]].to_numpy(dtype=float)).all()
    np.testing.assert_array_equal(forecasts['point'], forecasts[qcol(0.5)])


def adjust_bias(forecasts, panels, schedule, last_origin=None):
    """Shift all quantiles using strictly earlier verified raw-model errors."""
    output = forecasts.copy()
    values = ['point', *[qcol(q) for q in LEVELS]]
    pooled_keys = ['horizon']
    station_keys = ['horizon', 'station']
    for pollutant, panel in panels.items():
        groups = forecasts.loc[forecasts.pollutant.eq(pollutant)].groupby('origin')
        issued = []
        for origin in schedule.origins:
            if last_origin is not None and origin > last_origin:
                break
            current = groups.get_group(origin)
            ctx = panel.context(origin)
            # ctx.obs includes the origin day. Deliberately exclude it for calibration.
            observed = pd.DataFrame(ctx.obs[:-1], index=ctx.dates[:-1], columns=ctx.stations)
            earlier = [g.loc[g.target_date.lt(origin)] for g in issued]
            if earlier:
                available = pd.concat(earlier, ignore_index=True)
                dates = observed.index.get_indexer(available.target_date)
                stations = observed.columns.get_indexer(available.station)
                assert (dates >= 0).all() and (stations >= 0).all()
                available['error'] = available.point - observed.to_numpy()[dates, stations]
                available = available.loc[available.error.notna()]
                cohorts = available.groupby(['horizon', 'origin']).error.mean()
                pooled = cohorts.groupby(level='horizon').agg(['sum', 'count'])
                center = (pooled['sum'] / (pooled['count'] + 4)).rename('pooled')
                stats = available.groupby(station_keys).error.agg(['sum', 'count'])
                shift = (current[station_keys].join(center, on=pooled_keys)
                         .join(stats, on=station_keys).fillna(0))
                shift = (shift['sum'] + 8 * shift['pooled']) / (shift['count'] + 8)
                output.loc[current.index, values] = current[values].sub(shift, axis=0)
            # Keep raw predictions for estimating future errors. Start empty in each split.
            issued.append(current[['station', 'origin', 'target_date', 'horizon', 'point']])
    return output


def check_calibration(base, corrected, panels, schedule):
    np.testing.assert_allclose(corrected[qcol(.9)] - corrected[qcol(.1)],
                               base[qcol(.9)] - base[qcol(.1)], atol=1e-12, rtol=0)
    first = base.origin.eq(schedule.first)
    np.testing.assert_array_equal(corrected.loc[first, 'point'], base.loc[first, 'point'])
    for origin in schedule.origins[[0, 10, 20, 30, 40]]:
        from copy import copy

        poisoned = {label: copy(panel) for label, panel in panels.items()}
        for panel in poisoned.values():
            panel.obs = panel.obs.copy()
            panel.obs[panel.dates >= origin] = 99999
        result = adjust_bias(base, poisoned, schedule, last_origin=origin)
        mask = base.origin.eq(origin)
        values = ['point', *[qcol(q) for q in LEVELS]]
        np.testing.assert_array_equal(result.loc[mask, values], corrected.loc[mask, values])
    print('Causal bias adjustment passed cold-start, interval-width and poisoning checks.')


def compare_validation(previous, current, panels, diagnostics, out):
    earlier = pd.read_parquet(previous)
    assert earlier['variant'].eq('weather_fixed_params_audited').all()
    assert not validate_forecast_frame(earlier, allow_point_only=False)
    pd.testing.assert_frame_equal(earlier[KEYS].sort_values(KEYS).reset_index(drop=True),
                                  current[KEYS].sort_values(KEYS).reset_index(drop=True))
    scored = score_rows(pd.concat([earlier, current], ignore_index=True), panels, 'validation')
    paired = common_sample(scored)
    assert len(paired) == len(scored)
    aggregate(paired).to_csv(out / 'metrics_by_horizon.csv', index=False)
    aggregate(paired, by=('label', 'pollutant')).to_csv(out / 'metrics_by_pollutant.csv', index=False)
    flagged = diagnostics.loc[~diagnostics['first_converged'], ['pollutant', 'station']]
    flagged_rows = paired.merge(flagged, on=['pollutant', 'station'])
    aggregate(flagged_rows, by=('label', 'pollutant')).to_csv(out / 'flagged_station_metrics.csv', index=False)
    limits = {name: float(np.nanmax(p.obs[p.dates < Schedule.from_split('validation').first]))
              for name, p in panels.items()}
    records = []
    for name, fc in [('previous', earlier), ('audited', current)]:
        g = fc.merge(flagged, on=['pollutant', 'station'])
        for (pol, station), sub in g.groupby(['pollutant', 'station']):
            width = sub[qcol(.9)] - sub[qcol(.1)]
            records.append({'version': name, 'pollutant': pol, 'station': station,
                            'point_min': sub.point.min(), 'point_max': sub.point.max(),
                            'negative_points': int(sub.point.lt(0).sum()),
                            'above_training_network_max': int(sub.point.gt(limits[pol]).sum()),
                            'width80_median': width.median(), 'width80_max': width.max(),
                            'q05_min': sub[qcol(.05)].min(), 'q95_max': sub[qcol(.95)].max()})
    pd.DataFrame(records).to_csv(out / 'flagged_forecast_diagnostics.csv', index=False)
    print(aggregate(paired, by=('label', 'pollutant')).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--final', action='store_true', help="Use only after Marjorie's authorization")
    parser.add_argument('--compare', type=Path, help='Previous validation Parquet, optional')
    args = parser.parse_args()
    if (args.split == 'test') != args.final:
        parser.error('The locked test requires --split test --final after authorization.')
    if not 1 <= args.workers <= 24 or (args.final and args.workers > 2):
        parser.error('Use 1–24 workers for validation and at most two for an authorized final run.')
    if args.final and args.compare:
        parser.error('Validation comparison is unavailable in final mode.')
    schedule = Schedule.from_split(args.split)
    filename = f'sarimax_{args.split}.parquet'
    args.out.mkdir(parents=True, exist_ok=True)
    path, log = args.out / filename, args.out / 'test_runs.log'
    if path.exists() or (args.final and log.exists()):
        raise FileExistsError('Existing forecast or final audit log. Preserve it and review before rerunning.')
    panels, audit = {}, []
    for label, filename in [('NO2', 'no2_daily.parquet'), ('PM2.5', 'pm25_daily.parquet')]:
        frame = pd.read_parquet(args.project / 'data' / filename, engine='pyarrow', filters=[
            ('date', '>=', PANEL_START), ('date', '<=', schedule.end),
        ])
        frame['date'] = pd.to_datetime(frame.date)
        assert frame.pollutant.eq(label).all() and not frame.duplicated(['date', 'station']).any()
        assert frame.date.between(PANEL_START, schedule.end).all()
        panel = Panel(frame)
        assert len(panel.stations) == 84 and panel.dates.equals(pd.date_range(PANEL_START, schedule.end))
        assert make_origins(panel, args.split, step=3).equals(schedule.origins)
        panels[label] = panel
        audit.extend(verify_alignment_and_audit(frame, panel, schedule))
        if not args.final:
            with threadpool_limits(limits=1):
                checks(frame, panel, schedule)

    groups_per_pollutant = 1 if args.final else max(1, (args.workers + 1) // 2)
    groups = [panel.subset(tuple(stations)) for panel in panels.values()
              for stations in np.array_split(panel.stations, groups_per_pollutant)]
    if args.final:
        log.touch(exist_ok=False)
    start = perf_counter()
    if args.workers == 1:
        runs = [run_group(group, schedule, args.final, log, True) for group in groups]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_group, group, schedule, args.final, log) for group in groups]
            runs = [task.result() for task in tqdm(as_completed(futures), total=len(futures),
                                                   desc=f'{args.split} station groups')]
    elapsed = perf_counter() - start
    base = pd.concat([fc for fc, _, _ in runs], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    base_elapsed = elapsed
    correction_start = perf_counter()
    forecasts = adjust_bias(base, panels, schedule)
    correction_seconds = perf_counter() - correction_start
    elapsed += correction_seconds
    if not args.final:
        check_calibration(base, forecasts, panels, schedule)
        if args.compare:
            previous = pd.read_parquet(args.compare).sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(
                base.drop(columns='variant'), previous.drop(columns='variant'),
                check_exact=False, atol=1e-10, rtol=1e-10)
            print('Unadjusted rerun matches the audited baseline.')
    fit_records = [record for _, records, _ in runs for record in records]
    assert len(fit_records) == 168
    diagnostics = pd.DataFrame([{**r, 'first_converged': r['attempts'][0]['accepted'],
                                 'attempts': json.dumps(r['attempts'])} for r in fit_records])
    validate(forecasts, panels, schedule)
    forecasts.to_parquet(path, index=False)
    reopened = pd.read_parquet(path)
    validate(reopened, panels, schedule)
    pd.testing.assert_frame_equal(forecasts, reopened)
    diagnostics.sort_values(['pollutant', 'station']).to_csv(args.out / 'fit_diagnostics.csv', index=False)
    pd.DataFrame(audit, columns=['pollutant', 'scope', 'feature', 'missing', 'cells']).to_csv(
        args.out / 'weather_missingness.csv', index=False)
    timings = {}
    for pol in panels:
        values = [times for fc, _, times in runs if fc.pollutant.iloc[0] == pol]
        timings[pol] = {'first_origin_cpu_seconds': sum(v[0] for v in values),
                        'later_origin_cpu_seconds': float(sum(np.mean(v[1:]) for v in values))}
    stats = {'seconds': elapsed, 'base_seconds': base_elapsed,
             'correction_seconds': correction_seconds, 'workers': args.workers, 'rows': len(reopened),
             'origins': len(schedule.origins), 'fit_end': str(schedule.fit_end.date()), 'cpu': timings,
             'versions': {'numpy': np.__version__, 'pandas': pd.__version__,
                          'scipy': scipy.__version__, 'statsmodels': statsmodels.__version__},
             'selected': diagnostics.selected.value_counts().to_dict(),
             'initial_failures': int((~diagnostics.first_converged).sum())}
    (args.out / 'run_summary.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    if args.split == 'validation':
        aggregate(score_rows(reopened, panels, 'validation')).to_csv(
            args.out / 'bias_corrected_metrics.csv', index=False)
        if args.compare:
            compare_validation(args.compare, reopened, panels, diagnostics, args.out)
    print(f'OK: {len(reopened):,} rows in {path}; {elapsed:.2f} seconds; {stats["selected"]}',
          flush=True)


if __name__ == '__main__':
    main()
