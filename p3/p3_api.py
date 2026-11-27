"""P3 price-direction interface for P5 (drift / adaptation) and P1 (package).

    from p3_api import load_csv, fit, predict

    df = load_csv("nem_weather_halfhourly_2010_2026.csv")
    model = fit(df.loc[:"2014-12-31 23:30"], model_name="lgbm")         # raw CSV rows
    out = predict(model, df, start="2015-01-01", end="2015-12-31")      # one row per half-hour

Everything a retraining refits (scaler, one-hot encoder, the model) lives inside the
returned object, so one call to fit() = one retraining in the budget sense.
"""
import numpy as np
import pandas as pd

from price_features import N, build_table, feature_names, market_day, table_for_prediction
from p3_models import DEFAULT_PARAMS, make_model

LOOKBACK_DAYS = 10   # features of day k need market data from days k-9 .. k-1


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
    """Train one price-direction model.

    train_df:    raw rows of the released CSV (whole days, any period), e.g. a sliding window.
                 Its first ~9 days have incomplete lag features and are skipped. To use the
                 whole window, pass 10 extra days before it and set train_start to the
                 window's first day.
    model_name:  "lgbm" (selected model) or "logreg".
    params:      hyper-parameters; default = the ones chosen on 2014 (p3_models.DEFAULT_PARAMS).
    seed:        random seed (LightGBM row/column subsampling). Logistic regression is deterministic.
    halflife_days: optional recency weighting: a row that is h days older than the last training
                 day gets weight 0.5 ** (h / halflife_days). None = all rows weigh the same.
    Returns a fitted model with .feature_cols_, .model_name_, .train_period_ attributes.
    """
    params = dict(DEFAULT_PARAMS[model_name] if params is None else params)
    table = build_table(train_df)
    cols = feature_names(table)
    table = table.dropna(subset=["y_up"] + cols)
    if train_start is not None:
        table = table[table["day"] >= pd.Timestamp(train_start)]
    model = make_model(model_name, cols, params)
    if model_name == "lgbm":
        model.set_params(random_state=seed)
    fit_kw = {}
    if halflife_days is not None:
        age = (table["day"].max() - table["day"]).dt.days.to_numpy()
        w = 0.5 ** (age / halflife_days)
        key = "sample_weight" if model_name == "lgbm" else "logisticregression__sample_weight"
        fit_kw[key] = w
    model.fit(table[cols], table["y_up"].astype(int), **fit_kw)
    model.feature_cols_ = cols
    model.model_name_ = model_name
    model.train_period_ = (str(table["day"].min().date()), str(table["day"].max().date()))
    return model


def _proba(model, table):
    X = table[model.feature_cols_]
    if model.model_name_ == "logreg":          # sklearn LR cannot take NaN; never happens
        X = X.fillna(0.0)                      # after the first 9 days of the CSV
    return model.predict_proba(X)[:, 1]


def predict(model, df, start, end, label=None):
    """Day-ahead predictions for every half-hour of the days start..end (inclusive).

    df must contain the data up to `end` (it may contain more; later rows are not used for
    the features of earlier days, see price_features.check_no_leakage). Each day's features
    use only market data of earlier days plus that day's weather and calendar.

    Returns columns: timestamp, model, y_true, y_pred, c_true, c_pred, c_prob
    (y_* are NaN: demand is P2's task), sorted by timestamp.
    """
    part = _slice_days(df, pd.Timestamp(start) - pd.Timedelta(days=LOOKBACK_DAYS), end)
    table = build_table(part)
    table = table[table["day"] >= pd.Timestamp(start)]
    prob = _proba(model, table)
    return pd.DataFrame({
        "timestamp": table.index,
        "model": label or model.model_name_,
        "y_true": np.nan, "y_pred": np.nan,
        "c_true": table["y_up"].to_numpy(),
        "c_pred": (prob >= 0.5).astype(int),
        "c_prob": prob,
    }).reset_index(drop=True)


def predict_day(model, history, weather_next):
    """For P1's Forecaster.predict: 48 values of nsw_price_up for day D+1."""
    table = table_for_prediction(history, weather_next)
    return (_proba(model, table) >= 0.5).astype(int)
