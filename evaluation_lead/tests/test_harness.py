import numpy as np
import pandas as pd
import pytest

from evalkit import (Forecaster, ForecastResult, Panel, SeasonalNaive, cams_forecasts, make_origins,
                     run_backtest, score_rows, validate_forecast_frame)
from evalkit import leakage
from evalkit.metrics import aggregate, common_sample, paired_block_bootstrap, relative_mae
from evalkit.protocol import to_frame
from evalkit.report import write_report
from evalkit.synthetic import make_frame


@pytest.fixture(scope="module")
def frame():
    return make_frame("NO2", n_stations=5, seed=1)


@pytest.fixture(scope="module")
def panel(frame):
    return Panel(frame)


# ---------------------------------------------------------------- timing / origins
def test_origins_validation_and_test(panel):
    v = make_origins(panel, "validation", 3)
    t = make_origins(panel, "test", 3)
    assert v[0] == pd.Timestamp("2025-06-30") and v[-1] <= pd.Timestamp("2025-10-30")
    assert t[0] == pd.Timestamp("2025-10-31") and t[-1] <= pd.Timestamp("2026-10-30")
    assert (np.diff(t.to_numpy()).astype("timedelta64[D]").astype(int) == 3).all()


def test_test_split_is_locked(panel, tmp_path):
    with pytest.raises(PermissionError):
        run_backtest(SeasonalNaive(), panel, "test")
    run_backtest(SeasonalNaive(), panel, "test", step=30, final=True, log_path=str(tmp_path / "log"))
    assert (tmp_path / "log").read_text().count("seasonal_naive") == 1   # every test run is logged


def test_context_has_no_future_and_right_horizons(panel):
    o = pd.Timestamp("2025-12-10")
    ctx = panel.context(o)
    assert ctx.dates[-1] == o and ctx.obs.shape[0] == len(ctx.dates)
    assert list(ctx.horizons) == list(range(1, 8))
    assert (ctx.future_dates == o + pd.to_timedelta(ctx.horizons, unit="D")).all()
    end = panel.context(panel.last_date - pd.Timedelta(days=2))
    assert list(end.horizons) == [1, 2]                                   # no invented days past the data


def test_weather_lead_alignment():
    f = make_frame("NO2", n_stations=3, encode_leads=True)
    p = Panel(f, wind_as_sincos=False)
    ctx = p.context("2026-03-01")
    for j, h in enumerate(ctx.horizons):
        assert (ctx.future_weather[j] == h).all(), "horizon h must use the _h{h} column"
    assert (ctx.past_weather[-30:] == 1).all()                            # past days: lead-1 forecast
    leakage.check_horizon_alignment(f, p, ["2025-08-01", "2026-02-02"])


def test_validation_panel_blind_to_test(panel):
    leakage.check_validation_run_blind_to_test(panel)
    assert panel.truncate("2025-10-31").last_date == pd.Timestamp("2025-10-31")


# ---------------------------------------------------------------- leakage detectors
class Cheater(Forecaster):
    """Reads tomorrow's observation straight from the panel: must be caught."""
    name = "cheater"

    def __init__(self, panel):
        self.panel = panel

    def forecast(self, ctx):
        t = self.panel.dates.get_loc(ctx.origin)
        pt = np.stack([self.panel.obs[t + h] for h in ctx.horizons], axis=1)
        return ForecastResult(np.array([0.5]), pt[:, :, None], pt)


def test_peeking_model_is_detected(frame):
    with pytest.raises(leakage.LeakageError):
        leakage.check_no_peeking(Cheater, frame, ["2025-09-01"])


def test_honest_model_passes(frame):
    leakage.check_no_peeking(lambda p: SeasonalNaive(), frame, ["2025-09-01", "2025-10-05"])


def test_mase_scale_uses_history_only(frame):
    leakage.check_scale_history_only(frame)


def test_min_lag_rule():
    leakage.assert_min_lag([7, 14])
    with pytest.raises(leakage.LeakageError):
        leakage.assert_min_lag([1, 7])


# ---------------------------------------------------------------- baselines and files
def test_seasonal_naive_is_last_weeks_value(panel):
    o = pd.Timestamp("2025-09-10")
    ctx = panel.context(o)
    res = SeasonalNaive().forecast(ctx)
    t = len(ctx.dates) - 1
    for j, h in enumerate(ctx.horizons):
        exp = ctx.obs[t + h - 7]
        ok = ~np.isnan(exp)
        assert np.allclose(res.point[ok, j], exp[ok])


def test_forecast_frame_valid_and_sorted(panel):
    fc = run_backtest(SeasonalNaive(), panel, "validation", step=10)
    assert validate_forecast_frame(fc) == []
    bad = fc.copy()
    bad.loc[bad.index[0], "target_date"] += pd.Timedelta(days=1)
    assert any("timing" in p for p in validate_forecast_frame(bad))
    bad2 = fc.copy()
    bad2.loc[bad2.index[0], ["q0.1", "q0.9"]] = [5.0, 1.0]
    assert any("crossing" in p for p in validate_forecast_frame(bad2))


def test_quantile_crossing_is_repaired_on_ingest(panel):
    ctx = panel.context("2025-09-10")
    S, H = len(ctx.stations), len(ctx.horizons)
    q = np.random.default_rng(0).normal(size=(S, H, 3))                   # unsorted on purpose
    df = to_frame("m", "", ctx, ForecastResult(np.array([0.1, 0.5, 0.9]), q))
    assert (np.diff(df[["q0.1", "q0.5", "q0.9"]].to_numpy(), axis=1) >= 0).all()
    assert np.allclose(df["point"], df["q0.5"])


def test_cams_only_horizons_1_to_3(panel):
    o = make_origins(panel, "validation", 10)
    c = cams_forecasts(panel, o)
    assert c["horizon"].max() == 3 and validate_forecast_frame(c) == []


# ---------------------------------------------------------------- metrics by hand
def test_metrics_hand_computed(panel):
    # one station, one origin, perfect-width forecasts: check MAE, pinball, coverage, MASE
    st = panel.stations[0]
    ol = panel.obs_long()
    obs_val = float(ol.loc[(ol["station"] == st) & (ol["target_date"] == pd.Timestamp("2025-11-02")), "obs"].iloc[0])
    if np.isnan(obs_val):
        pytest.skip("synthetic gap")
    fc = pd.DataFrame({"model": "m", "variant": "", "pollutant": "NO2", "station": st,
                       "origin": pd.Timestamp("2025-11-01"), "horizon": 1,
                       "target_date": pd.Timestamp("2025-11-02"), "point": [obs_val + 2.0],
                       "q0.1": [obs_val - 1.0], "q0.25": [obs_val - 0.5], "q0.5": [obs_val + 2.0],
                       "q0.75": [obs_val + 3.0], "q0.9": [obs_val + 4.0]})
    rows = score_rows(fc, {"NO2": panel}, "test")
    r = rows.iloc[0]
    assert r["ae"] == pytest.approx(2.0) and r["err"] == pytest.approx(2.0)
    assert r["pin_0.5"] == pytest.approx(0.5 * 2.0)                       # obs below q0.5 by 2
    assert r["pin_0.1"] == pytest.approx(0.1 * 1.0)                       # obs above q0.1 by 1
    assert r["pin_0.9"] == pytest.approx(0.1 * 4.0)                       # obs below q0.9 by 4: (1-0.9)*4
    assert r["cover80"] == 1.0 and r["width80"] == pytest.approx(5.0)
    assert r["ase"] == pytest.approx(2.0 / panel.history_scale()[st])


def test_end_to_end_report_and_skill(panel, tmp_path):
    parts = [run_backtest(SeasonalNaive(), panel, "validation", step=6)]
    o = make_origins(panel, "validation", 6)
    parts.append(cams_forecasts(panel, o))
    fc = pd.concat(parts, ignore_index=True)
    rows = score_rows(fc, {"NO2": panel}, "validation")
    assert rows["target_date"].max() <= pd.Timestamp("2025-10-31")        # scored on window days only
    res = write_report(rows, str(tmp_path))
    agg = res["by_horizon"]
    assert set(agg["horizon"]) == set(range(1, 8))
    rel = res["with_cams_relative_mae"]
    assert (rel[rel["label"] == "seasonal_naive"]["rel_mae"].round(6) == 1).all()
    # on the synthetic data CAMS (obs + noise) must beat seasonal naive at horizon 1
    assert rel[(rel["label"] == "cams_mos") & (rel["horizon"] == 1)]["rel_mae"].iloc[0] < 1
    assert (tmp_path / "mase_by_horizon.png").exists()
    b = paired_block_bootstrap(common_sample(rows, ["cams_mos", "seasonal_naive"]), "cams_mos",
                               "seasonal_naive", 1, "NO2")
    assert b["hi"] < 0                                                   # CAMS significantly better here


def test_common_sample_drops_missing_cams_days(panel):
    o = make_origins(panel, "validation", 6)
    fc = pd.concat([run_backtest(SeasonalNaive(), panel, "validation", step=6),
                    cams_forecasts(panel, o)], ignore_index=True)
    rows = score_rows(fc, {"NO2": panel}, "validation")
    c = common_sample(rows)
    n = c.groupby("label").size()
    assert n.nunique() == 1 and n.iloc[0] < (rows["label"] == "seasonal_naive").sum()
