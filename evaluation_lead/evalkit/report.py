"""Tables (CSV) and charts (PNG) for the slides and the report."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import (aggregate, common_sample, relative_mae, reliability, station_table)

PALETTE = ["#1f2a44", "#d1495b", "#2e86ab", "#edae49", "#66a182", "#8d6b94", "#7a7a7a"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def plot_horizon_curves(agg: pd.DataFrame, metric: str, path: str, title: str = "") -> None:
    pols = sorted(agg["pollutant"].unique())
    fig, axes = plt.subplots(1, len(pols), figsize=(5.2 * len(pols), 3.8), squeeze=False, sharey=False)
    labels = list(agg["label"].unique())
    for ax, pol in zip(axes[0], pols):
        for i, lab in enumerate(labels):
            g = agg[(agg["pollutant"] == pol) & (agg["label"] == lab)].sort_values("horizon")
            ax.plot(g["horizon"], g[metric], marker="o", ms=4, lw=2, color=PALETTE[i % len(PALETTE)], label=lab)
        ax.set_title(pol, loc="left", fontsize=11)
        ax.set_xlabel("forecast horizon (days)")
        ax.set_ylabel(metric)
        _style(ax)
    axes[0][-1].legend(frameon=False, fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reliability(rows: pd.DataFrame, path: str) -> None:
    rel = reliability(rows)
    if rel.empty:
        return
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    for i, (lab, g) in enumerate(rel.groupby("label")):
        ax.plot(g["level"], g["observed_share"], marker="o", ms=3, lw=2, color=PALETTE[i % len(PALETTE)], label=lab)
    ax.set_xlabel("quantile level")
    ax.set_ylabel("share of observations below it")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_by_month(rows: pd.DataFrame, path: str, horizon: int = 1) -> None:
    """MASE by target month at one horizon: shows whether a model's edge holds in the most recent
    months (training-data contamination check) and in winter episodes."""
    d = rows[rows["horizon"] == horizon]
    t = d.groupby(["label", "pollutant", "month", "station"])["ase"].mean().groupby(
        ["label", "pollutant", "month"]).mean().reset_index()
    pols = sorted(t["pollutant"].unique())
    fig, axes = plt.subplots(1, len(pols), figsize=(5.6 * len(pols), 3.8), squeeze=False)
    for ax, pol in zip(axes[0], pols):
        for i, (lab, g) in enumerate(t[t["pollutant"] == pol].groupby("label")):
            ax.plot(g["month"], g["ase"], marker="o", ms=3, lw=2, color=PALETTE[i % len(PALETTE)], label=lab)
        ax.set_title(f"{pol}, horizon {horizon}", loc="left", fontsize=11)
        ax.set_ylabel("MASE")
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        _style(ax)
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(rows: pd.DataFrame, outdir: str, ref_label: str = "seasonal_naive",
                 cams_label: str = "cams_mos") -> dict:
    """rows = score_rows(...). Writes tables and charts, returns the main tables."""
    os.makedirs(outdir, exist_ok=True)
    res = {}
    no_cams = rows[rows["label"] != cams_label]
    # A. all models, horizons 1-7, each on the days where ALL non-CAMS models have a forecast
    a = common_sample(no_cams)
    res["by_horizon"] = aggregate(a)
    res["by_station"] = station_table(a)
    if ref_label in set(a["label"]):
        res["relative_mae"] = relative_mae(a, ref_label)
    res["by_month"] = aggregate(a, by=("label", "pollutant", "month"))
    # B. including CAMS, horizons 1-3, on days where every method (CAMS too) has a value
    if cams_label in set(rows["label"]):
        b = common_sample(rows)
        res["with_cams_by_horizon"] = aggregate(b)
        if ref_label in set(b["label"]):
            res["with_cams_relative_mae"] = relative_mae(b, ref_label)
    for k, v in res.items():
        v.to_csv(os.path.join(outdir, f"{k}.csv"), index=False)
    plot_horizon_curves(res["by_horizon"], "mase", os.path.join(outdir, "mase_by_horizon.png"),
                        "MASE by horizon (lower is better)")
    if "with_cams_by_horizon" in res:
        plot_horizon_curves(res["with_cams_by_horizon"], "mase", os.path.join(outdir, "mase_with_cams.png"),
                            "MASE incl. CAMS, common days")
    if "pin_avg" in a:
        plot_horizon_curves(res["by_horizon"].dropna(subset=["pin_avg"]), "spin_avg",
                            os.path.join(outdir, "scaled_pinball_by_horizon.png"),
                            "Scaled average pinball loss (lower is better)")
        plot_reliability(a[a["horizon"] == 1].dropna(subset=["pin_avg"]), os.path.join(outdir, "reliability_h1.png"))
    plot_by_month(a, os.path.join(outdir, "mase_by_month_h1.png"))
    return res
