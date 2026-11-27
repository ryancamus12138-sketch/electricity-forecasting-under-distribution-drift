"""Final package (demo with P3's price model). Demand is a placeholder for P2's model."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from price_features import N, table_for_prediction


class Forecaster:
    def __init__(self, artifact_dir: str):
        # load only, no training
        self.price_model = joblib.load(os.path.join(artifact_dir, "price_lgbm.joblib"))
        with open(os.path.join(artifact_dir, "config.json")) as fh:
            self.cols = json.load(fh)["price_features"]

    def predict(self, history: pd.DataFrame, weather_next: pd.DataFrame) -> pd.DataFrame:
        # price direction: features use only history (up to end of day D) + weather of D+1
        table = table_for_prediction(history, weather_next)
        prob = self.price_model.predict_proba(table[self.cols])[:, 1]
        price_up = (prob >= 0.5).astype(int)

        # demand: PLACEHOLDER = same half-hour yesterday (replace with P2's model)
        demand = history["nsw_demand"].iloc[-N:].to_numpy(float)

        return pd.DataFrame({"nsw_demand_mw": demand, "nsw_price_up": price_up},
                            index=weather_next.index)
