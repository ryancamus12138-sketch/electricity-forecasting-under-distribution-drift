"""P2 demand features: one row per half-hour of target day D+1.

Same layout and leakage rule as p3/price_features.py:
  * market data (demand, prices) from days <= D only (i.e. lagged by >= 1 day),
  * weather of day D+1 (allowed by the spec) and calendar information.
`check_no_leakage()` verifies this by blanking day D+1's market data.

The same function works for training (full CSV) and for prediction
(history + weather_next with NaN market columns for day D+1).
"""
import warnings

import numpy as np
import pandas as pd
import holidays

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")

N = 48
MARKET_COLS = ["nsw_demand", "nsw_price", "qld_demand", "qld_price", "vic_demand", "vic_price"]
COMFORT_LOW, COMFORT_HIGH = 18.0, 22.0     # deg C: below -> heating, above -> cooling


def market_day(index):
    """Same convention as harness/dayahead.py: timestamp marks the END of the interval."""
    return (index - pd.Timedelta("30min")).normalize()


def to_matrix(df, col):
    """(n_days, 48) array of one column; assumes whole days in order."""
    return df[col].to_numpy(float).reshape(-1, N)


def lag(a, k):
    """Value of array a from k days before (axis 0); NaN-padded."""
    out = np.full(a.shape, np.nan)
    out[k:] = a[:-k]
    return out


def build_table(df):
    """Feature table indexed by timestamp (half-hours of target days), with
    feature columns, 'day', and target 'y' (NSW demand, NaN when not known).
    Also 'base_yesterday' and 'base_lastweek' = the two spec baselines.
    """
    # keep whole market days only (48 rows each)
    days = market_day(df.index)
    counts = pd.Series(days).value_counts()
    df = df[days.isin(counts[counts == N].index)]
    days = market_day(df.index)
    day_index = pd.DatetimeIndex(days[::N])
    n_days = len(day_index)

    Y = to_matrix(df, "nsw_demand")
    rep = lambda v: np.repeat(np.asarray(v, float)[:, None], N, axis=1)   # day value -> 48 columns

    f = {}
    # ---- lagged demand (day D and earlier) ----
    f["lag1"] = lag(Y, 1)                                   # same half-hour on day D   (= baseline 1)
    f["lag7"] = lag(Y, 7)                                   # same half-hour on day D-6 (= baseline 2)
    f["lag2"] = lag(Y, 2)
    f["mean7_slot"] = np.nanmean(np.stack([lag(Y, k) for k in range(1, 8)]), axis=0)  # 7-day avg of this half-hour
    f["day_mean_lag1"] = rep(lag(Y.mean(axis=1), 1))       # level of day D
    f["day_max_lag1"] = rep(lag(Y.max(axis=1), 1))
    f["shape_lag1"] = f["lag1"] / f["day_mean_lag1"]        # daily shape of day D (level-free)

    # ---- weather of D+1 (Sydney drives NSW demand) and change from day D ----
    T = to_matrix(df, "syd_temp")
    f["syd_temp"] = T
    f["heat_deg"] = np.clip(COMFORT_LOW - T, 0, None)       # heating need
    f["cool_deg"] = np.clip(T - COMFORT_HIGH, 0, None)      # cooling need
    f["tmax"] = rep(T.max(axis=1))
    f["tmin"] = rep(T.min(axis=1))
    f["dtemp"] = T - lag(T, 1)                              # warmer/colder than yesterday
    f["dtmax"] = rep(T.max(axis=1) - lag(T, 1).max(axis=1))
    for c in ("syd_rh", "syd_cloud", "syd_solar"):
        f[c] = to_matrix(df, c)
    f["dsolar"] = f["syd_solar"] - lag(f["syd_solar"], 1)   # rooftop PV lowers operational demand
    f["bne_temp"] = to_matrix(df, "bne_temp")
    f["mel_temp"] = to_matrix(df, "mel_temp")

    # ---- calendar of D+1 ----
    years = range(day_index.year.min(), day_index.year.max() + 1)
    hol = holidays.Australia(subdiv="NSW", years=years)
    is_hol = np.array([d in hol for d in day_index.date], float)
    dow = day_index.day_of_week.to_numpy()
    off = ((dow >= 5) | (is_hol == 1)).astype(float)
    f["dow"] = rep(dow)
    f["holiday"] = rep(is_hol)
    f["weekend_or_hol"] = rep(off)
    f["prev_weekend_or_hol"] = rep(lag(off, 1))             # Monday after a weekend etc.
    f["doy_sin"] = rep(np.sin(2 * np.pi * day_index.dayofyear / 365.25))
    f["doy_cos"] = rep(np.cos(2 * np.pi * day_index.dayofyear / 365.25))
    per = np.tile(np.arange(N), (n_days, 1)).astype(float)
    f["period"] = per
    f["per_sin"] = np.sin(2 * np.pi * per / N)
    f["per_cos"] = np.cos(2 * np.pi * per / N)

    out = pd.DataFrame({k: v.ravel() for k, v in f.items()}, index=df.index)
    out["day"] = np.repeat(day_index, N)
    out["y"] = Y.ravel()                                    # target: demand of D+1
    out["base_yesterday"] = out["lag1"]
    out["base_lastweek"] = out["lag7"]
    return out


NON_FEATURES = ("day", "y", "year", "base_yesterday", "base_lastweek")


def feature_names(table):
    return [c for c in table.columns if c not in NON_FEATURES]


def table_for_prediction(history, weather_next):
    """Feature rows for day D+1 only, built exactly like in training."""
    nxt = pd.DataFrame(np.nan, index=weather_next.index, columns=history.columns)
    nxt[weather_next.columns] = weather_next
    recent = pd.concat([history.iloc[-N * 10:], nxt])       # 10 days is enough for all lags
    return build_table(recent).iloc[-N:]


def check_no_leakage(df, target_day):
    """Features for target_day must not change when its market data is hidden."""
    days = market_day(df.index)
    target_day = pd.Timestamp(target_day)
    history = df[days < target_day]
    weather_next = df.loc[days == target_day].drop(columns=MARKET_COLS)
    a = table_for_prediction(history, weather_next)
    full = build_table(df[days <= target_day].iloc[-N * 11:])
    b = full.loc[a.index]
    cols = feature_names(a)
    return np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True)
