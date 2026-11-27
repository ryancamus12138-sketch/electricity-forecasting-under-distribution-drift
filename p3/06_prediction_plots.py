"""P3 step 6: predicted vs observed price direction for selected periods, and accuracy by time of day.
Usage: python 06_prediction_plots.py path/to/csv      (run 04_export_for_p5.py first)

Outputs (p3/outputs/):
  week_valid_2014.png      a validation week (models trained 2010-2013)
  week_worst_2025.png      the 2025 week where the frozen model lost most to the baseline,
                           with a model retrained on 2022-2024 for comparison
  balacc_by_period.png     balanced accuracy by half-hour of day, 2015-2026 (frozen vs baseline)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from p3_api import fit, load_csv, predict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def balacc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return np.mean([np.mean(p[y == c] == c) for c in (0, 1) if np.any(y == c)]) * 100


df = load_csv(sys.argv[1])
P = pd.read_parquet(os.path.join(OUT, "p3_frozen_predictions.parquet"))
P["day"] = (P.timestamp - pd.Timedelta("30min")).dt.normalize()
price = df["nsw_price"]
daymean = price.groupby((price.index - pd.Timedelta("30min")).normalize()).mean()


def week_plot(start, rows, title, fname):
    """rows: list of (label, DataFrame with timestamp, c_true, c_pred) for the 7 days from start."""
    start = pd.Timestamp(start)
    days = pd.date_range(start, periods=7)
    idx = price.index[(price.index > start) & (price.index <= start + pd.Timedelta(days=7))]
    thr = pd.Series([daymean[d - pd.Timedelta(days=1)] for d in (idx - pd.Timedelta("30min")).normalize()],
                    index=idx)
    first = rows[0][1].set_index("timestamp").loc[idx]
    grid = [first.c_true.to_numpy()] + [r.set_index("timestamp").loc[idx].c_pred.to_numpy() for _, r in rows]
    labels = ["Observed"] + [f"{lab} (bal. acc. {balacc(first.c_true, r.set_index('timestamp').loc[idx].c_pred):.0f}%)"
                             for lab, r in rows]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 0.35 * len(grid)]})
    a1.plot(idx, price.loc[idx], lw=1, label="NSW price")
    a1.step(idx, thr, where="post", c="r", ls="--", lw=1.2, label="Threshold: mean price of previous day")
    hi = np.nanpercentile(price.loc[idx], 98)
    a1.set_ylim(min(price.loc[idx].min(), 0) - 10, max(hi * 1.3, thr.max() * 1.1))
    a1.set_ylabel("NSW price ($/MWh)"); a1.legend(loc="upper left", fontsize=8)
    a1.set_title(title)
    a2.imshow(np.vstack(grid), aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#d9d9d9", "#2c7fb8"]),
              extent=[idx[0], idx[-1], len(grid) - 0.5, -0.5])
    a2.set_yticks(range(len(grid))); a2.set_yticklabels(labels, fontsize=8)
    a2.set_xlabel("Time (AEST)  —  blue = class 1 (price above threshold), grey = class 0")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)


def pick(model, split=None):
    q = P[P.model == model] if split is None else P[(P.model == model) & (P.split == split)]
    return q[["timestamp", "c_true", "c_pred"]]


# 1) a validation week in 2014 (winter, Monday-Sunday)
w14 = "2014-07-14"
week_plot(w14, [("LightGBM", pick("lgbm", "valid")), ("Logistic Regression", pick("logreg", "valid")),
                ("Baseline: yesterday", pick("baseline_yesterday", "valid"))],
          "Validation week 14-20 July 2014 (models trained on 2010-2013)", "week_valid_2014.png")

# 2) worst 2025 week for the frozen LightGBM relative to the baseline
sim = P[(P.split == "simulation") & (P.day.dt.year == 2025)].copy()
sim["week"] = sim.day - pd.to_timedelta(sim.day.dt.day_of_week, unit="D")
wk = sim.groupby(["week", "model"]).apply(lambda g: balacc(g.c_true, g.c_pred), include_groups=False).unstack()
wk = wk[sim.groupby("week").day.nunique() == 7]
worst = (wk.lgbm - wk.baseline_yesterday).idxmin()
recent = fit(df.loc["2021-12-22":"2025-01-01 00:00"], "lgbm", train_start="2022-01-01")
retrained = predict(recent, df, worst, worst + pd.Timedelta(days=6))
week_plot(worst, [("LightGBM frozen (2010-2014)", pick("lgbm")),
                  ("LightGBM retrained (2022-2024)", retrained[["timestamp", "c_true", "c_pred"]]),
                  ("Baseline: yesterday", pick("baseline_yesterday"))],
          f"Week of {worst.date()}: frozen model's worst week of 2025 vs the baseline",
          "week_worst_2025.png")
print("Worst 2025 week:", worst.date(), wk.loc[worst].round(1).to_dict())

# 3) balanced accuracy by half-hour of day (2015-2026)
S = P[P.split == "simulation"].copy()
S["period"] = ((S.timestamp - pd.Timedelta("30min")).dt.hour * 2 + (S.timestamp - pd.Timedelta("30min")).dt.minute // 30)
bp = S.groupby(["period", "model"]).apply(lambda g: balacc(g.c_true, g.c_pred), include_groups=False).unstack()
fig, ax = plt.subplots(figsize=(9, 3.8))
hours = (bp.index + 1) / 2
for m, lab, ls in (("lgbm", "LightGBM (frozen)", "-"), ("logreg", "Logistic Regression (frozen)", "-"),
                   ("baseline_yesterday", "Baseline: yesterday", "--")):
    ax.plot(hours, bp[m], ls=ls, marker=".", label=lab)
ax.set_xlabel("Hour of day (end of half-hour, AEST)"); ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("Balanced accuracy by time of day, 2015-2026"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "balacc_by_period.png"), dpi=150)
bp.round(1).to_csv(os.path.join(OUT, "balacc_by_period.csv"))
print("Hardest half-hours for LightGBM:\n", bp.lgbm.nsmallest(5).round(1).to_string())
print("Easiest:\n", bp.lgbm.nlargest(5).round(1).to_string())
