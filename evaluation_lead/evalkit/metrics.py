"""Scoring. All metrics are computed per row, averaged over days within each station first,
then over stations (every station weighs the same), per pollutant and horizon.

Primary point metric: MASE (scale = in-history seasonal-naive MAE, lag 7, per station).
Skill: relative MAE vs seasonal naive (geometric mean over stations).
Probabilistic: pinball loss at the required levels + average pinball over all levels
(approximates CRPS) + coverage and width of the 80 % interval. RMSE and bias are diagnostics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REQUIRED_LEVELS, WINDOWS, qcol
from .protocol import label_of, level_cols, levels_of


def score_rows(fc: pd.DataFrame, panels: dict, split: str | None = "test") -> pd.DataFrame:
    """Join forecasts with observations; one scored row per forecast with a valid observation."""
    parts = []
    for pol, g in fc.groupby("pollutant"):
        panel = panels[pol]
        obs = panel.obs_long()
        d = g.merge(obs, on=["station", "target_date"], how="left")
        d = d.merge(panel.history_scale(), left_on="station", right_index=True, how="left")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["label"] = label_of(df)
    if split:
        lo, hi = (pd.Timestamp(x) for x in WINDOWS[split])
        df = df[(df["target_date"] >= lo) & (df["target_date"] <= hi)]
    df = df[df["obs"].notna() & df["point"].notna()].copy()
    df["err"] = df["point"] - df["obs"]
    df["ae"] = df["err"].abs()
    df["se"] = df["err"] ** 2
    df["ase"] = df["ae"] / df["scale"]
    lv = levels_of(df)
    pins = []
    for l, c in zip(lv, level_cols(df)):
        diff = df["obs"] - df[c]
        df[f"pin_{l:g}"] = np.maximum(l * diff, (l - 1) * diff)
        pins.append(f"pin_{l:g}")
    if pins:
        df["pin_avg"] = df[pins].mean(axis=1)
        df["spin_avg"] = df["pin_avg"] / df["scale"]
        if all(c in df for c in (qcol(0.1), qcol(0.9))):
            df["cover80"] = ((df["obs"] >= df[qcol(0.1)]) & (df["obs"] <= df[qcol(0.9)])).astype(float)
            df["width80"] = df[qcol(0.9)] - df[qcol(0.1)]
    df["month"] = df["target_date"].dt.to_period("M").astype(str)
    return df.reset_index(drop=True)


def common_sample(rows: pd.DataFrame, labels=None,
                  keys=("pollutant", "station", "origin", "horizon")) -> pd.DataFrame:
    """Keep only forecasts that exist for ALL compared labels (same days, same stations)."""
    if labels is not None:
        rows = rows[rows["label"].isin(labels)]
    n = rows["label"].nunique()
    cnt = rows.groupby(list(keys))["label"].transform("nunique")
    return rows[cnt == n]


def _metric_cols(rows: pd.DataFrame) -> list:
    cols = ["ae", "ase", "se", "err"]
    cols += [f"pin_{l:g}" for l in REQUIRED_LEVELS if f"pin_{l:g}" in rows]
    cols += [c for c in ("pin_avg", "spin_avg", "cover80", "width80") if c in rows]
    return cols


def station_table(rows: pd.DataFrame, by=("label", "pollutant", "horizon")) -> pd.DataFrame:
    """One line per (by..., station)."""
    cols = _metric_cols(rows)
    t = rows.groupby(list(by) + ["station"])[cols].mean()
    t["n"] = rows.groupby(list(by) + ["station"]).size()
    t = t.rename(columns={"ae": "mae", "ase": "mase", "err": "bias"})
    t["rmse"] = np.sqrt(t.pop("se"))
    return t.reset_index()


def aggregate(rows: pd.DataFrame, by=("label", "pollutant", "horizon")) -> pd.DataFrame:
    """Average over days within station, then over stations."""
    st = station_table(rows, by)
    metric = [c for c in st.columns if c not in list(by) + ["station", "n"]]
    out = st.groupby(list(by))[metric].mean()
    out["n_stations"] = st.groupby(list(by))["station"].nunique()
    out["n_obs"] = st.groupby(list(by))["n"].sum()
    return out.reset_index()


def relative_mae(rows: pd.DataFrame, ref_label: str, by=("label", "pollutant", "horizon")) -> pd.DataFrame:
    """Geometric mean over stations of MAE(model)/MAE(ref). < 1 means better than the reference.
    Call it on common_sample(...) so both sides use the same days."""
    st = station_table(rows, by)
    keys = [c for c in by if c != "label"] + ["station"]
    ref = st[st["label"] == ref_label][keys + ["mae"]].rename(columns={"mae": "mae_ref"})
    m = st.merge(ref, on=keys)
    m["lr"] = np.log(m["mae"] / m["mae_ref"])
    out = m.groupby(list(by))["lr"].mean().rename("rel_mae").reset_index()
    out["rel_mae"] = np.exp(out["rel_mae"])
    out["skill_vs_" + ref_label] = 1 - out["rel_mae"]
    return out


def paired_block_bootstrap(rows: pd.DataFrame, a: str, b: str, horizon: int, pollutant: str,
                           metric: str = "ae", block: int = 5, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of metric(a) - metric(b) on the common sample, with a 95 % moving-block bootstrap
    interval over origins (origins are autocorrelated, so blocks of `block` consecutive origins).
    Negative = a is better. Stations are averaged first (they are correlated within a day)."""
    d = common_sample(rows[(rows["horizon"] == horizon) & (rows["pollutant"] == pollutant)], [a, b])
    p = d.pivot_table(index=["origin", "station"], columns="label", values=metric)
    diff = (p[a] - p[b]).groupby(level="origin").mean().sort_index().to_numpy()
    n = len(diff)
    if n < 3:
        return {"mean_diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_origins": n}
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boots = diff[idx].mean(axis=1)
    return {"mean_diff": float(diff.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "n_origins": n}


def reliability(rows: pd.DataFrame) -> pd.DataFrame:
    """Share of observations below each predicted quantile, per label (ideal: equals the level)."""
    recs = []
    for lab, g in rows.groupby("label"):
        for l, c in zip(levels_of(g), level_cols(g)):
            recs.append({"label": lab, "level": l, "observed_share": float((g["obs"] <= g[c]).mean())})
    return pd.DataFrame(recs)
