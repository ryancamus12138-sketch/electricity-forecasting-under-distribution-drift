"""Rebuild the two Stage 3 LightGBM models from the released CSV."""
import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

if __package__:
    from .features import (PRICE_LOG_DECIMALS, PRICE_LOG_FEATURES, build_demand_table,
                           build_price_table, feature_names, final_model_inputs, market_day)
else:
    from features import (PRICE_LOG_DECIMALS, PRICE_LOG_FEATURES, build_demand_table,
                          build_price_table, feature_names, final_model_inputs, market_day)

CUTOFF = pd.Timestamp("2026-10-31")
WARMUP = pd.Timedelta(days=10)
SEED = 0
COMMON = dict(random_state=SEED, n_jobs=2, verbose=-1, deterministic=True,
              force_col_wise=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
DEMAND = dict(n_estimators=1000, num_leaves=63, learning_rate=0.05, min_child_samples=100)
PRICE = dict(n_estimators=500, num_leaves=63, learning_rate=0.03,
             min_child_samples=200, class_weight="balanced")


def training_window(df, years, build, target):
    start = CUTOFF - pd.DateOffset(years=years) + pd.Timedelta(days=1)
    # A market day's last interval is timestamped midnight of the following date.
    history = df.loc[start - WARMUP : CUTOFF + pd.Timedelta(days=1)]
    table = build(history)
    cols = feature_names(table)
    rows = table[table.day.between(start, CUTOFF)].dropna(subset=[target, *cols])
    expected_rows = ((CUTOFF - start).days + 1) * 48
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} {target} rows, found {len(rows)}")
    return final_model_inputs(rows, cols), rows[target], [start.date().isoformat(), CUTOFF.date().isoformat()]


def train(csv_path, artifact_dir):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp").sort_index()
    if df.index.has_duplicates or market_day(df.index).max() != CUTOFF:
        raise ValueError("Expected the released CSV ending on market day 2026-10-31")
    demand_x, demand_y, demand_period = training_window(df, 2, build_demand_table, "y")
    price_x, price_y, price_period = training_window(df, 3, build_price_table, "y_up")
    demand = LGBMRegressor(**COMMON, **DEMAND).fit(demand_x, demand_y)
    demand.feature_cols_ = list(demand_x.columns)
    demand.model_name_ = "lgbm"
    demand.train_period_ = tuple(demand_period)
    price = LGBMClassifier(**COMMON, **PRICE).fit(price_x, price_y.astype(int))

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "price_features": list(price_x.columns), "price_train_period": price_period,
        "window_years": 3, "seed": SEED, "lgbm_params": {**COMMON, **PRICE},
        "demand_features": list(demand_x.columns), "demand_train_period": demand_period,
        "demand_window_years": 2, "demand_lgbm_params": {**COMMON, **DEMAND},
        "rounded_price_features": {name: PRICE_LOG_DECIMALS for name in PRICE_LOG_FEATURES},
        "price_rank": "one-field numeric record quicksort; inverse of the resulting permutation",
    }
    # Serialize all three successfully before replacing any existing file.
    with TemporaryDirectory(dir=artifact_dir) as work:
        staged = Path(work)
        joblib.dump(demand, staged / "demand_lgbm.joblib")
        joblib.dump(price, staged / "price_lgbm.joblib")
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name in ("demand_lgbm.joblib", "price_lgbm.joblib", "config.json"):
            (staged / name).replace(artifact_dir / name)
    print(f"Demand: {demand_period[0]} to {demand_period[1]}, {len(demand_y):,} intervals")
    print(f"Price:  {price_period[0]} to {price_period[1]}, {len(price_y):,} intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--artifact-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts")
    args = parser.parse_args()
    train(args.csv, args.artifact_dir)
