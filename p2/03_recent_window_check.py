"""P2 step 3: Stage 3 choice of the training window for the final demand model.
Usage: python 03_recent_window_check.py path/to/nem_weather_halfhourly_2010_2026.csv   (~3 min)

As the spec suggests, the last part of the simulation is kept aside to check the choice:
every candidate is trained on data up to 2025-06-30 and scored on 2025-07-01 .. 2026-10-31.

Outputs (p2/outputs/):
  window_choice.csv / .png    MAPE / MAE of every candidate (and the baseline) on the held-out period
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p2_api import fit, load_csv, predict
from demand_features import build_table

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
LOOK = pd.Timedelta(days=10)
END, TEST = "2025-06-30", ("2025-07-01", "2026-10-31")


def mape(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) / np.asarray(y)) * 100)


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def train(df, end, years, name="lgbm", halflife=None):
    """Train on the `years` years ending on day `end` (None = all data since 2010)."""
    end = pd.Timestamp(end)
    upto = df.loc[: end + pd.Timedelta(days=1)]          # includes the (end+1) 00:00 interval
    if years is None:
        return fit(upto, name, halflife_days=halflife)
    start = end - pd.DateOffset(years=years) + pd.Timedelta(days=1)
    return fit(upto.loc[start - LOOK:], name, train_start=start, halflife_days=halflife)


df = load_csv(sys.argv[1])
t = build_table(df)
t = t[(t["day"] >= TEST[0]) & (t["day"] <= TEST[1])]
rows = [{"model": "baseline_yesterday", "window": "-", "mape": mape(t.y, t.base_yesterday),
         "mae": mae(t.y, t.base_yesterday)}]

cands = [("frozen (2010-2014)", "frozen", None), ("1 year", 1, None), ("2 years", 2, None),
         ("3 years", 3, None), ("5 years", 5, None), ("all data (2010-)", None, None),
         ("all data, half-life 1 year", None, 365), ("all data, half-life 2 years", None, 730)]
for name in ("lgbm", "ridge"):
    for label, yrs, hl in cands:
        m = fit(df.loc[:"2015-01-01 00:00"], name) if yrs == "frozen" else train(df, END, yrs, name, hl)
        out = predict(m, df, *TEST)
        rows.append({"model": name, "window": label, "train_period": " .. ".join(m.train_period_),
                     "mape": mape(out.y_true, out.y_pred), "mae": mae(out.y_true, out.y_pred)})
        print(rows[-1])

res = pd.DataFrame(rows)
b = res.loc[0, "mape"]
res["I_vs_baseline"] = 100 * (1 - res["mape"] / b)       # the live-evaluation score
res = res.round(3)
res.to_csv(os.path.join(OUT, "window_choice.csv"), index=False)
print(f"\nHeld-out {TEST[0]} .. {TEST[1]} (trained up to {END}):\n", res.to_string(index=False))
best = res[res.model == "lgbm"].sort_values("mape").iloc[0]
print(f"\nBest LightGBM window: {best.window}  (MAPE {best.mape:.2f}%, I = {best.I_vs_baseline:.1f})")

fig, ax = plt.subplots(figsize=(9, 4))
labels = [c[0] for c in cands]
x = np.arange(len(labels))
for k, (name, lab) in enumerate((("lgbm", "LightGBM"), ("ridge", "Ridge"))):
    v = res[res.model == name].set_index("window").loc[labels, "mape"]
    ax.bar(x + (k - 0.5) * 0.38, v, width=0.38, label=lab)
ax.axhline(b, color="k", ls="--", label="Baseline: yesterday")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right")
ax.set_ylabel("MAPE (%)"); ax.set_title(f"Training window, scored on {TEST[0]} .. {TEST[1]}")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "window_choice.png"), dpi=150)
