"""P3 step 1: price-direction EDA.
Usage: python 01_eda_price.py path/to/nem_weather_halfhourly_2010_2026.csv
Outputs (in p3/outputs/): class_share_by_year.png, baseline_by_year.csv/.png, spike_example.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from price_features import build_table, check_no_leakage, market_day, N

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


def balanced_accuracy(y, yhat):
    y, yhat = np.asarray(y, int), np.asarray(yhat, int)
    rec = [np.mean(yhat[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(rec) * 100)


def accuracy(y, yhat):
    return float(np.mean(np.asarray(y, int) == np.asarray(yhat, int)) * 100)


df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"], index_col="timestamp").sort_index()
t = build_table(df).dropna(subset=["y_up", "up_lag7"])
t["year"] = t["day"].dt.year

# 0) leakage check on a few random days
rng = np.random.default_rng(0)
days = pd.DatetimeIndex(t["day"].unique())
sample = rng.choice(days[20:], 5, replace=False)
print("No-leakage check:", all(check_no_leakage(df, d) for d in sample))

# 1) class-1 share by year
share = t.groupby("year")["y_up"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 3.5))
share.plot(marker="o", ax=ax)
ax.axhline(50, ls="--", c="grey", lw=1)
ax.set_xlabel("Year"); ax.set_ylabel("Class 1 share (%)")
ax.set_title("Share of half-hours priced above the previous day's mean, by year")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "class_share_by_year.png"), dpi=150)

# daily share distribution: how often is a day almost all one class?
daily_share = t.groupby("day")["y_up"].mean()
extreme = (daily_share.lt(0.1) | daily_share.gt(0.9)).groupby(daily_share.index.year).mean() * 100

# 2) baselines by year
rows = []
for yr, g in t.groupby("year"):
    rows.append({"year": yr,
                 "class1_share_%": g.y_up.mean() * 100,
                 "days_almost_one_class_%": extreme.get(yr, np.nan),
                 "yesterday_acc": accuracy(g.y_up, g.up_lag1),
                 "yesterday_balacc": balanced_accuracy(g.y_up, g.up_lag1),
                 "lastweek_acc": accuracy(g.y_up, g.up_lag7),
                 "lastweek_balacc": balanced_accuracy(g.y_up, g.up_lag7),
                 "always0_balacc": 50.0})
base = pd.DataFrame(rows).set_index("year").round(1)
base.to_csv(os.path.join(OUT, "baseline_by_year.csv"))
print(base.to_string())

fig, ax = plt.subplots(figsize=(8, 3.5))
base[["yesterday_balacc", "lastweek_balacc"]].plot(marker="o", ax=ax)
ax.set_xlabel("Year"); ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("Price-direction baselines by year")
ax.legend(["Same half-hour yesterday", "Same half-hour last week"])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "baseline_by_year.png"), dpi=150)

# 3) spike example: the day D with the largest mean/median gap, and day D+1
P = df["nsw_price"].to_numpy().reshape(-1, N)
dmean, dmed = P.mean(1), np.median(P, 1)
d_idx = int(np.argmax(dmean - dmed))
day_list = pd.DatetimeIndex(market_day(df.index)[::N])
hours = np.arange(1, N + 1) / 2
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
axes[0].plot(hours, P[d_idx]); axes[0].axhline(dmean[d_idx], c="r", ls="--", label=f"mean = {dmean[d_idx]:.0f}")
axes[0].set_title(f"Day D = {day_list[d_idx].date()} (spike)")
axes[1].plot(hours, P[d_idx + 1]); axes[1].axhline(dmean[d_idx], c="r", ls="--", label="threshold = mean of day D")
up_next = (P[d_idx + 1] > dmean[d_idx]).mean() * 100
axes[1].set_title(f"Day D+1: {up_next:.0f}% of half-hours in class 1")
for a in axes:
    a.set_xlabel("Hour of day"); a.set_ylabel("NSW price ($/MWh)"); a.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "spike_example.png"), dpi=150)
print(f"Spike example: D = {day_list[d_idx].date()}, mean {dmean[d_idx]:.0f}, "
      f"median {dmed[d_idx]:.0f}, class-1 share on D+1 = {up_next:.0f}%")
