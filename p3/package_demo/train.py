"""Rebuild artifacts/ from the released CSV only (P3 price part of the final package).

Usage: python train.py path/to/nem_weather_halfhourly_2010_2026.csv

Price direction: LightGBM trained on the last 3 years of the file (Stage 3 choice, see
p3/07_final_model_and_liveweek.py), hyper-parameters chosen on 2014, fixed seed 0.
Demand: PLACEHOLDER (same half-hour yesterday) until P2's model is merged in.
Runs in under a minute on 2 CPUs.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from price_features import build_table, feature_names

WINDOW_YEARS = 3
SEED = 0
LGBM_PARAMS = {"n_estimators": 500, "num_leaves": 63, "learning_rate": 0.03,
               "min_child_samples": 200, "class_weight": "balanced",
               "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8}

csv_path = sys.argv[1]
df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp").sort_index()

table = build_table(df)
cols = feature_names(table)
table = table.dropna(subset=["y_up"] + cols)
last_day = table["day"].max()
start = last_day - pd.DateOffset(years=WINDOW_YEARS) + pd.Timedelta(days=1)
train = table[table["day"] >= start]

model = LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1, **LGBM_PARAMS)
model.fit(train[cols], train["y_up"].astype(int))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
os.makedirs(out, exist_ok=True)
joblib.dump(model, os.path.join(out, "price_lgbm.joblib"))
with open(os.path.join(out, "config.json"), "w") as fh:
    json.dump({"price_features": cols, "price_train_period": [str(start.date()), str(last_day.date())],
               "window_years": WINDOW_YEARS, "seed": SEED, "lgbm_params": LGBM_PARAMS}, fh, indent=1)
print(f"Price model trained on {start.date()} .. {last_day.date()} ({len(train)} half-hours), "
      f"saved to {out}")
