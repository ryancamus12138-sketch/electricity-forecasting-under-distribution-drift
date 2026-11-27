"""P3 step 3 (quick check): does a model trained on recent years beat the baseline on 2026?
Frozen (2010-2014) vs sliding window (3 years before 2026) LightGBM, scored on Jan-Oct 2026.
Usage: python 03_recent_window_check.py path/to/csv
"""
import sys

import numpy as np
import pandas as pd

from price_features import build_table, feature_names
from p3_models import fit_model, predict_up


def balanced_accuracy(y, yhat):
    y, yhat = np.asarray(y, int), np.asarray(yhat, int)
    return float(np.mean([np.mean(yhat[y == c] == c) for c in (0, 1) if np.any(y == c)]) * 100)


df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"], index_col="timestamp").sort_index()
t = build_table(df)
t = t.dropna(subset=["y_up"] + feature_names(t))
yr = t["day"].dt.year
test = t[yr == 2026]

res = {"baseline_yesterday": balanced_accuracy(test.y_up, test.up_lag1)}
for label, rows in (("frozen 2010-2014", t[yr <= 2014]),
                    ("window 2023-2025", t[(yr >= 2023) & (yr <= 2025)]),
                    ("all data 2010-2025", t[yr <= 2025])):
    for name in ("lgbm", "logreg"):
        m = fit_model(name, rows)
        res[f"{name} | {label}"] = balanced_accuracy(test.y_up, predict_up(m, test))
print("Balanced accuracy on Jan-Oct 2026 (%):")
for k, v in res.items():
    print(f"  {k:32s} {v:5.1f}   gain vs baseline {v - res['baseline_yesterday']:+5.1f} pp")
