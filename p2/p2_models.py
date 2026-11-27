"""P2 model definitions (demand regression): Ridge (linear) and LightGBM (tree boosting).
P5 should use p2_api.py; this file is the lower level.
"""
import json
import os

from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["period", "dow"]          # one-hot for the linear model only

# Fallback values; 02_stage1_models.py writes the ones chosen on 2014 to outputs/best_params.json
DEFAULT_PARAMS = {
    "ridge": {"alpha": 10.0},
    "lgbm": {"n_estimators": 600, "num_leaves": 63, "learning_rate": 0.05,
             "min_child_samples": 100},
}
_best = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "best_params.json")
if os.path.exists(_best):
    with open(_best) as fh:
        DEFAULT_PARAMS.update(json.load(fh))


def make_model(name, cols, params, seed=0):
    if name == "ridge":
        cat = [c for c in CATEGORICAL if c in cols]
        num = [c for c in cols if c not in cat]
        parts = [("num", StandardScaler(), num)]
        if cat:
            parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
        pre = ColumnTransformer(parts)
        return make_pipeline(pre, Ridge(**params))
    if name == "lgbm":
        return LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=seed, n_jobs=2, verbose=-1, **params)
    raise ValueError(name)
