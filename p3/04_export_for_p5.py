"""Export P3 frozen predictions in the team format and show how P5 retrains.
Usage: python 04_export_for_p5.py path/to/nem_weather_halfhourly_2010_2026.csv

Writes outputs/p3_frozen_predictions.parquet (and .csv.gz):
  timestamp, model, y_true, y_pred, c_true, c_pred, c_prob   sorted by timestamp, model
  models: lgbm, logreg (frozen, trained on 2010-2014), baseline_yesterday, baseline_lastweek
  period: validation year 2014 (models trained on 2010-2013, split="valid")
          and 2015-01-01 .. 2026-10-31 (models refit on 2010-2014, split="simulation")
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from p3_api import fit, load_csv, predict
from price_features import build_table

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

df = load_csv(sys.argv[1])
parts = []

# --- validation year 2014: models trained on 2010-2013 (Stage 1 selection) ---
for name in ("lgbm", "logreg"):
    m = fit(df.loc[:"2014-01-01 00:00"], name)
    parts.append(predict(m, df, "2014-01-01", "2014-12-31").assign(split="valid"))

# --- frozen models: refit on 2010-2014, predict 2015-01-01 .. 2026-10-31 ---
for name in ("lgbm", "logreg"):
    t0 = time.time()
    m = fit(df.loc[:"2015-01-01 00:00"], name)
    print(f"fit {name} on {m.train_period_}: {time.time() - t0:.1f} s")
    parts.append(predict(m, df, "2015-01-01", "2026-10-31").assign(split="simulation"))

# --- baselines in the same format ---
t = build_table(df)
t = t[t["day"] >= pd.Timestamp("2014-01-01")]
for name, col in (("baseline_yesterday", "up_lag1"), ("baseline_lastweek", "up_lag7")):
    parts.append(pd.DataFrame({
        "timestamp": t.index, "model": name, "y_true": np.nan, "y_pred": np.nan,
        "c_true": t["y_up"].to_numpy(), "c_pred": t[col].astype(int).to_numpy(), "c_prob": np.nan,
        "split": np.where(t["day"].dt.year == 2014, "valid", "simulation")}))

P = pd.concat(parts, ignore_index=True).sort_values(["timestamp", "model"]).reset_index(drop=True)
P["c_true"] = P["c_true"].astype(int)
P.to_parquet(os.path.join(OUT, "p3_frozen_predictions.parquet"), index=False)
P.to_csv(os.path.join(OUT, "p3_frozen_predictions.csv.gz"), index=False)
print(P.head(8).to_string())
print(P.groupby(["split", "model"]).size())


def balacc(g):
    return np.mean([np.mean(g.c_pred[g.c_true == c] == c) for c in (0, 1)]) * 100


print("\nBalanced accuracy by split (%):")
print(P.groupby(["split", "model"]).apply(balacc, include_groups=False).round(2).to_string())

# --- determinism check: same data + seed -> identical predictions ---
a = fit(df.loc[:"2015-01-01 00:00"], "lgbm")
b = fit(df.loc[:"2015-01-01 00:00"], "lgbm")
pa, pb = predict(a, df, "2025-01-01", "2025-01-31"), predict(b, df, "2025-01-01", "2025-01-31")
print("\nDeterministic (same seed):", np.array_equal(pa.c_prob, pb.c_prob))

# --- example retraining, as P5 would do it: 3-year sliding window ending 2022-12-31 ---
window = df.loc["2019-12-22":"2023-01-01 00:00"]           # 10 extra days of lookback
m = fit(window, "lgbm", train_start="2020-01-01")
out = predict(m, df, "2023-01-01", "2023-12-31", label="lgbm_window3y")
print("Example retrain", m.train_period_, "-> 2023 balanced acc:", round(balacc(out), 2))
