"""Frozen, demand-profile input drift detector for end-of-day use by P5.

No retraining is performed. A day D signal is available after day D finishes
and can affect the forecast for day D+1 at the earliest.
"""
from collections import deque
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


class InputDriftDetector:
    def __init__(self, artifact_dir):
        artifact_dir = Path(artifact_dir)
        models = joblib.load(artifact_dir / "daytype_models.joblib")
        self.pca = models["pca"]
        self.kmeans = models["kmeans"]
        self.config = json.loads((artifact_dir / "detector_config.json").read_text(encoding="utf-8"))
        self.history = deque(self.config["initial_distances"], maxlen=self.config["window_days"])
        self.last_day = pd.Timestamp(self.config["state_start_day"])
        self.consecutive_high = 0

    def observe(self, day, demand_profile):
        """Observe 48 ordered, interval-end demand values after a market day ends.

        The first call must be 2015-01-01; subsequent calls must be consecutive
        market days. Instantiate a fresh detector for each historical replay.
        """
        day = pd.Timestamp(day)
        if day.tzinfo is not None or day != day.normalize():
            raise ValueError("day must be a timezone-naive market date at midnight")
        if day != self.last_day + pd.Timedelta(days=1):
            raise ValueError("Observations must be consecutive days, starting on 2015-01-01")
        demand = np.asarray(demand_profile, dtype=float)
        if demand.shape != (48,) or not np.isfinite(demand).all() or (demand <= 0).any():
            raise ValueError("Provide exactly 48 finite, positive NSW demand values")
        normalized = demand / demand.mean()
        features = self.pca.transform(normalized.reshape(1, -1))
        distances = self.kmeans.transform(features)[0]
        cluster = int(np.argmin(distances))
        distance = float(distances[cluster])
        self.history.append(distance)
        score = float(np.mean(self.history))
        is_high = score > self.config["threshold"]
        self.consecutive_high = self.consecutive_high + 1 if is_high else 0
        self.last_day = day
        return {
            "day": day,
            "cluster": cluster,
            "distance": distance,
            "distance_7d": score,
            "above_threshold": is_high,
            "consecutive_high": self.consecutive_high,
            "drift_alarm": self.consecutive_high == self.config["consecutive_days"],
            "effective_from": day + pd.Timedelta(days=1)
        }
