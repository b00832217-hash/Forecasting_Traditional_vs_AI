'''
tests.py: is a difference in error between two models real, or could it be luck? (Appendix A)
Two tests on the same series:
--> paired moving-block bootstrap (official evalkit test, blocks of 5 forecast dates, 2,000 resamples)
--> Diebold-Mariano test with a Newey-West variance (4 lags), Holm correction across days ahead
Needs output/rows.parquet from score_all.py. Run from the repository folder: python significance/tests.py
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "evaluation_lead"))
from evalkit.metrics import common_sample, paired_block_bootstrap

rows = pd.read_parquet(here / "output" / "rows.parquet")


def daily_diff(a, b, pollutant, horizons):
    '''Loss difference a - b per forecast date: stations first, then days ahead --> one number per date'''
    d = rows[(rows["pollutant"] == pollutant) & rows["horizon"].isin(horizons)]
    d = common_sample(d, [a, b])
    p = d.pivot_table(index=["origin", "horizon", "station"], columns="label", values="ae")
    diff = (p[a] - p[b]).groupby(level=["origin", "horizon"]).mean().groupby(level="origin").mean()
    return diff.sort_index().to_numpy()


def bootstrap(diff, block=5, n_boot=2000, seed=0):
    '''Same moving-block bootstrap as evalkit, for any series of daily differences --> 95% interval'''
    n = len(diff)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boots = diff[idx].mean(axis=1)
    return np.quantile(boots, 0.025), np.quantile(boots, 0.975)


def diebold_mariano(diff, lags=4):
    '''Mean difference / its standard error, Newey-West (Bartlett) variance
    --> allows for correlation between nearby forecast dates'''
    n = len(diff)
    e = diff - diff.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    dm = diff.mean() / np.sqrt(var / n)
    return dm, 2 * stats.t.sf(abs(dm), df=n - 1)


def holm(pvals):
    '''Holm correction: testing 7 days ahead at once must not create false positives'''
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adjusted[i] = min(1, running)
    return adjusted


#Best AI model per pollutant (with weather) and its history-only version
best = {"NO2": "chronos2_weather", "PM2.5": "t0gamma_weather"}
history = {"NO2": "chronos2_history", "PM2.5": "t0gamma_history"}
week, cams_days = list(range(1, 8)), [1, 2, 3]
comparisons = [
    ("Best AI vs seasonal naive", lambda p: (best[p], "naive"), week),
    ("Best AI vs SARIMAX", lambda p: (best[p], "sarimax"), week),
    ("Best AI vs LightGBM", lambda p: (best[p], "lightgbm"), week),
    ("LightGBM vs SARIMAX", lambda p: ("lightgbm", "sarimax"), week),
    ("Best AI: with weather vs history only", lambda p: (best[p], history[p]), week),
    ("Best AI vs Timestral", lambda p: (best[p], "timestral_weather"), week),
    ("Chronos-2 vs t0-gamma", lambda p: ("chronos2_weather", "t0gamma_weather"), week),
    ("Best AI vs CAMS (days 1-3)", lambda p: (best[p], "cams"), cams_days),
    ("LightGBM vs CAMS (days 1-3)", lambda p: ("lightgbm", "cams"), cams_days),
]

results = []
for name, pair, days in comparisons:
    for pollutant in ("NO2", "PM2.5"):
        a, b = pair(pollutant)
        #All days ahead together
        diff = daily_diff(a, b, pollutant, days)
        lo, hi = bootstrap(diff)
        dm, p = diebold_mariano(diff)
        #Each day ahead on its own: official bootstrap + DM with Holm correction
        per_day = [paired_block_bootstrap(rows, a, b, h, pollutant) for h in days]
        p_days = holm(np.array([diebold_mariano(daily_diff(a, b, pollutant, [h]))[1] for h in days]))
        results.append({
            "comparison": name, "pollutant": pollutant, "n_dates": len(diff),
            "mean_diff": diff.mean(), "lo": lo, "hi": hi, "dm_p": p,
            "days_clear_bootstrap": sum((r["hi"] < 0) or (r["lo"] > 0) for r in per_day),
            "days_clear_dm_holm": int((p_days < 0.05).sum()), "days": len(days),
            #Robustness: no lags (ignores autocorrelation) and 8 lags, bootstrap blocks of 3 and 10
            "dm_p_lag0": diebold_mariano(diff, 0)[1], "dm_p_lag8": diebold_mariano(diff, 8)[1],
            "interval_block3": tuple(round(x, 3) for x in bootstrap(diff, block=3)),
            "interval_block10": tuple(round(x, 3) for x in bootstrap(diff, block=10)),
        })

table = pd.DataFrame(results)
table.to_csv(here / "output" / "tests.csv", index=False)
pd.set_option("display.width", 250)
print(table.round(3).to_string())
