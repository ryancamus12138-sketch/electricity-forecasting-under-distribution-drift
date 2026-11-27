"""P3 model definitions. P5 (adaptation) calls fit_model(name, train_table, params)
to retrain on any window; predict_up(model, table) returns 0/1 predictions.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from price_features import feature_names

CATEGORICAL = ["period", "dow"]          # one-hot for the linear model only

# chosen in 02_stage1_models.py on validation year 2014
DEFAULT_PARAMS = {
    "logreg": {"C": 0.01, "class_weight": None},
    "lgbm": {"n_estimators": 500, "num_leaves": 63, "learning_rate": 0.03,
             "min_child_samples": 200, "class_weight": "balanced"},
}


def make_model(name, cols, params):
    if name == "logreg":
        num = [c for c in cols if c not in CATEGORICAL]
        pre = ColumnTransformer([
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])
        return make_pipeline(pre, LogisticRegression(max_iter=2000, **params))
    if name == "lgbm":
        return LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=0, n_jobs=2, verbose=-1, **params)
    raise ValueError(name)


def fit_model(name, train_table, params=None):
    """train_table: output of build_table(), rows with known target only."""
    params = DEFAULT_PARAMS[name] if params is None else params
    cols = feature_names(train_table)
    tr = train_table.dropna(subset=["y_up"] + cols)    # drops the first ~9 days (lags undefined)
    model = make_model(name, cols, params)
    model.fit(tr[cols], tr["y_up"].astype(int))
    model.feature_cols_ = cols
    return model


def predict_proba_up(model, table):
    X = table[model.feature_cols_].fillna(0.0) if hasattr(model, "steps") else table[model.feature_cols_]
    return model.predict_proba(X)[:, 1]


def predict_up(model, table):
    return (predict_proba_up(model, table) >= 0.5).astype(int)
