"""P2 demand interface for P5 (drift / adaptation) and P1 (package). Same shape as p3/p3_api.py.

    from p2_api import load_csv, fit, predict

    df = load_csv("nem_weather_halfhourly_2010_2026.csv")
    model = fit(df.loc[:"2015-01-01 00:00"], model_name="lgbm")       # 2010-2014 -> frozen model
    out = predict(model, df, start="2015-01-01", end="2015-12-31")     # one row per half-hour

Everything a retraining refits (scaler, one-hot encoder, the model) lives inside the
returned object, so one call to fit() = one retraining in the budget sense.
"""
import numpy as np
import pandas as pd

from demand_features import build_table, feature_names, market_day, table_for_prediction
from p2_models import DEFAULT_PARAMS, make_model

LOOKBACK_DAYS = 10   # features of day k need market data from days k-7 .. k-1 (+ margin)


def load_csv(path):
    """Same reading as harness/dayahead.load_dataset."""
    return pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp").sort_index()


def _slice_days(df, start=None, end=None):
    d = market_day(df.index)
    keep = np.ones(len(df), bool)
    if start is not None:
        keep &= d >= pd.Timestamp(start)
    if end is not None:
        keep &= d <= pd.Timestamp(end)
    return df[keep]


def fit(train_df, model_name="lgbm", params=None, seed=0, train_start=None, halflife_days=None):
    """Train one demand model.

    train_df:    The lag features of a day need the 7 days before it, so the first 7 days of train_df cannot be used as training rows and are dropped (no information from outside train_df is used). To train on a full window, pass 10 extra days before it and set train_start to the window’s first day; the extra days are then only used to compute lags.
    model_name:  "lgbm" (selected model) or "ridge".
    params:      hyper-parameters; default = the ones chosen on 2014 (p2_models.DEFAULT_PARAMS).
    seed:        random seed (LightGBM row/column subsampling). Ridge is deterministic.
    halflife_days: optional recency weighting: weight 0.5 ** (age_in_days / halflife_days).
    """
    params = dict(DEFAULT_PARAMS[model_name] if params is None else params)
    table = build_table(train_df)
    cols = feature_names(table)
    table = table.dropna(subset=["y"] + cols)
    if train_start is not None:
        table = table[table["day"] >= pd.Timestamp(train_start)]
    model = make_model(model_name, cols, params, seed)
    fit_kw = {}
    if halflife_days is not None:
        age = (table["day"].max() - table["day"]).dt.days.to_numpy()
        w = 0.5 ** (age / halflife_days)
        key = "sample_weight" if model_name == "lgbm" else "ridge__sample_weight"
        fit_kw[key] = w
    model.fit(table[cols], table["y"], **fit_kw)
    model.feature_cols_ = cols
    model.model_name_ = model_name
    model.train_period_ = (str(table["day"].min().date()), str(table["day"].max().date()))
    return model


def _predict_values(model, table):
    X = table[model.feature_cols_]
    if model.model_name_ == "ridge":          # Ridge cannot take NaN; only the first days of the CSV
        X = X.fillna(X.mean())
    return model.predict(X)


def predict(model, df, start, end, label=None):
    """Day-ahead demand predictions for every half-hour of the days start..end (inclusive).

    df must contain the data up to `end`. Each day's features use only market data of
    earlier days plus that day's weather and calendar (see demand_features.check_no_leakage).

    Returns columns: timestamp, model, y_true, y_pred, c_true, c_pred, c_prob
    (c_* are NaN: price direction is P3's task), sorted by timestamp.
    """
    part = _slice_days(df, pd.Timestamp(start) - pd.Timedelta(days=LOOKBACK_DAYS), end)
    table = build_table(part)
    table = table[table["day"] >= pd.Timestamp(start)]
    return pd.DataFrame({
        "timestamp": table.index,
        "model": label or model.model_name_,
        "y_true": table["y"].to_numpy(),
        "y_pred": _predict_values(model, table),
        "c_true": np.nan, "c_pred": np.nan, "c_prob": np.nan,
    }).reset_index(drop=True)


def predict_day(model, history, weather_next):
    """For P1's Forecaster.predict: 48 demand values (MW) for day D+1."""
    table = table_for_prediction(history, weather_next)
    return _predict_values(model, table)
