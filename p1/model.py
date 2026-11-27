"""Model package: day-ahead NSW demand and price direction for the 48 half-hours of day D+1.

Both models are LightGBM models fitted by train.py and loaded from artifacts/.
Features use only history (up to the end of day D), the weather of day D+1 and calendar
information; they are computed by the same features.py that train.py uses.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from features import N, price_table_for_prediction as table_for_prediction
from features import demand_table_for_prediction, final_model_inputs


def _predict_values(model, table):
    X = final_model_inputs(table, model.feature_cols_)
    if model.model_name_ == "ridge":          # Ridge cannot take NaN; only the first days of the CSV
        X = X.fillna(X.mean())
    return model.predict(X)


def predict_day(model, history, weather_next):
    """48 demand values (MW) for day D+1."""
    table = demand_table_for_prediction(history, weather_next)
    return _predict_values(model, table)


class Forecaster:
    def __init__(self, artifact_dir: str):
        # load only, no training
        self.price_model = joblib.load(os.path.join(artifact_dir, "price_lgbm.joblib"))
        with open(os.path.join(artifact_dir, "config.json")) as fh:
            self.cols = json.load(fh)["price_features"]
        self.demand_model = joblib.load(os.path.join(artifact_dir, "demand_lgbm.joblib"))

    def predict(self, history: pd.DataFrame, weather_next: pd.DataFrame) -> pd.DataFrame:
        # price direction: features use only history (up to end of day D) + weather of D+1
        table = table_for_prediction(history, weather_next)
        prob = self.price_model.predict_proba(final_model_inputs(table, self.cols))[:, 1]
        price_up = (prob >= 0.5).astype(int)

        # demand: features use only history (up to end of day D) + weather of D+1
        demand = predict_day(self.demand_model, history, weather_next)

        return pd.DataFrame({"nsw_demand_mw": demand, "nsw_price_up": price_up},
                            index=weather_next.index)
