"""Features for both tasks: one row per half-hour of target day D+1.

  build_demand_table(df)   demand regression: target 'y' (NSW demand in MW)
  build_price_table(df)    price direction: target 'y_up' (1 if above the mean price of day D)

Leakage rule: every feature for target day k uses
  * market data (prices, demand) from days <= k-1 only, and
  * weather of day k (allowed by the spec) and calendar information.
`check_no_leakage()` below verifies this by blanking day k's market data.

The same functions work for training (full CSV) and for prediction
(history + weather_next with NaN market columns for day D+1).
"""
import warnings

import numpy as np
import pandas as pd
import holidays

# The prediction day has NaN market values on purpose; nan-means over it are expected.
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom")

N = 48
EPS = 1e-6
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
    out = np.full_like(a, np.nan, dtype=float)
    out[k:] = a[:-k]
    return out


def _rank_within_day(M):
    """Reproduce the original scalar quicksort ordering of equal prices.

    NumPy may dispatch a plain float sort to CPU-specific implementations with
    different tie orderings. A one-field structured key uses the generic sort
    path with the pinned NumPy version. The inverse ranks a permutation with
    unique entries. This preserves the tie convention used by the archived simulation run.
    """
    price_keys = M.view([("price", M.dtype)])
    order = price_keys.argsort(axis=1, kind="quicksort", order="price")
    return order.argsort(axis=1, kind="stable") / (N - 1)


def _whole_days(df):
    """Rows of whole market days only, and the day of each 48-row block."""
    # keep whole market days only (a plain df.loc["2020-01-01":...] slice starts with the
    # 00:00 interval of the previous day, which would break the 48-per-day layout)
    days = market_day(df.index)
    counts = pd.Series(days).value_counts()
    df = df[days.isin(counts[counts == N].index)]
    days = market_day(df.index)
    day_index = pd.DatetimeIndex(days[::N])
    return df, day_index


def build_demand_table(df):
    """Return a DataFrame indexed by timestamp (half-hours of target days) with
    feature columns, 'day' and target 'y' (NSW demand, NaN when not known).
    Also 'base_yesterday' and 'base_lastweek' = the two spec baselines.

    df: whole days, in order, same columns as the released CSV.
    """
    df, day_index = _whole_days(df)
    n_days = len(day_index)

    Y = to_matrix(df, "nsw_demand")
    rep = lambda v: np.repeat(np.asarray(v, float)[:, None], N, axis=1)   # day value -> 48 columns

    f = {}
    # lagged demand (day D and earlier)
    f["lag1"] = lag(Y, 1)                                   # same half-hour on day D   (= baseline 1)
    f["lag7"] = lag(Y, 7)                                   # same half-hour on day D-6 (= baseline 2)
    f["lag2"] = lag(Y, 2)
    # 7-day average of this half-hour
    f["mean7_slot"] = np.nanmean(np.stack([lag(Y, k) for k in range(1, 8)]), axis=0)
    f["day_mean_lag1"] = rep(lag(Y.mean(axis=1), 1))       # level of day D
    f["day_max_lag1"] = rep(lag(Y.max(axis=1), 1))
    f["shape_lag1"] = f["lag1"] / f["day_mean_lag1"]        # daily shape of day D (level-free)

    # weather of D+1 (Sydney drives NSW demand) and its change from D (same half-hour)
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

    # calendar of D+1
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
    # target: demand of D+1 (NaN if demand unknown)
    out["y"] = Y.ravel()
    out["base_yesterday"] = out["lag1"]
    out["base_lastweek"] = out["lag7"]
    return out


def build_price_table(df):
    """Return a DataFrame indexed by timestamp (half-hours of target days) with
    feature columns, 'day', 'period' and target 'y_up' (NaN when not known).

    df: whole days, in order, same columns as the released CSV.
    """
    df, day_index = _whole_days(df)
    n_days = len(day_index)

    P = to_matrix(df, "nsw_price")
    Dm = to_matrix(df, "nsw_demand")
    Pv, Pq = to_matrix(df, "vic_price"), to_matrix(df, "qld_price")

    # statistics of each day (used later, shifted by >= 1 day)
    day_mean = P.mean(axis=1)
    day_std = P.std(axis=1)
    day_median = np.median(P, axis=1)
    day_max = P.max(axis=1)
    rank = _rank_within_day(P)
    up_own = (P > day_mean[:, None]).astype(float)       # above its own day's mean

    mean_prev = lag(day_mean, 1)                  # mean price of day D  (= threshold)
    std_prev = lag(day_std, 1)
    med_prev = lag(day_median, 1)
    max_prev = lag(day_max, 1)
    P1, P7 = lag(P, 1), lag(P, 7)                 # same half-hour on D and D-6

    # 7-day median of daily means before D (typical price level)
    dm = pd.Series(day_mean)
    typical_mean = dm.shift(2).rolling(7, min_periods=7).median().to_numpy()

    f = {}
    # threshold-relative price position on day D and D-6 (scale-free)
    f["z_lag1"] = (P1 - mean_prev[:, None]) / (std_prev[:, None] + 1.0)
    f["z_lag7"] = (P7 - mean_prev[:, None]) / (std_prev[:, None] + 1.0)
    f["up_lag1"] = (P1 > mean_prev[:, None]).astype(float)          # = baseline 1
    f["up_lag7"] = (P7 > mean_prev[:, None]).astype(float)          # = baseline 2
    f["rank_lag1"] = lag(rank, 1)
    # how often this half-hour was above its own day's mean over the last 7 days
    f["up_share_7d"] = np.nanmean(np.stack([lag(up_own, k) for k in range(1, 8)]), axis=0)
    f["rank_mean_7d"] = np.nanmean(np.stack([lag(rank, k) for k in range(1, 8)]), axis=0)

    # day-level "was day D unusual?" features (spike effect)
    with np.errstate(divide="ignore", invalid="ignore"):
        day_feats = {
            "skew_prev": (mean_prev - med_prev) / (std_prev + 1.0),    # spike -> mean >> median
            "share_above_prev": lag(up_own.mean(axis=1), 1),
            "max_over_mean_prev": np.log1p(np.clip(max_prev - mean_prev, 0, None)),
            "level_vs_typical": np.sign(mean_prev - typical_mean)
                                * np.log1p(np.abs(mean_prev - typical_mean)),
            "neg_share_prev": lag((P < 0).mean(axis=1), 1),
        }
    for k, v in day_feats.items():
        f[k] = np.repeat(v[:, None], N, axis=1)

    # neighbouring states on day D (interconnected market)
    for name, M in (("vic", Pv), ("qld", Pq)):
        Ml = lag(M, 1)
        m = np.nanmean(Ml, axis=1, keepdims=True)
        s = np.nanstd(Ml, axis=1, keepdims=True)
        f[f"{name}_z_lag1"] = (Ml - m) / (s + 1.0)

    # demand on day D (relative to its own mean -> drift-robust)
    D1 = lag(Dm, 1)
    f["demand_rel_lag1"] = D1 / (np.nanmean(D1, axis=1, keepdims=True) + EPS)

    # weather of D+1 and its change from D (same half-hour)
    for city in ("syd", "mel", "bne"):
        T = to_matrix(df, f"{city}_temp")
        S = to_matrix(df, f"{city}_solar")
        f[f"{city}_temp"] = T
        f[f"{city}_dtemp"] = T - lag(T, 1)
        f[f"{city}_dsolar"] = S - lag(S, 1)
        f[f"{city}_dtempmax"] = np.repeat((T.max(1) - lag(T, 1).max(1))[:, None], N, axis=1)
    f["syd_solar"] = to_matrix(df, "syd_solar")
    f["syd_cloud"] = to_matrix(df, "syd_cloud")

    # calendar of D+1
    hol = holidays.Australia(subdiv="NSW", years=range(day_index.year.min(), day_index.year.max() + 1))
    is_hol = np.array([d in hol for d in day_index.date], float)
    dow = day_index.day_of_week.to_numpy()
    cal = {
        "dow": dow.astype(float),
        "weekend_or_hol": ((dow >= 5) | (is_hol == 1)).astype(float),
        "prev_weekend_or_hol": lag(((dow >= 5) | (is_hol == 1)).astype(float), 1),
        "doy_sin": np.sin(2 * np.pi * day_index.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * day_index.dayofyear / 365.25),
    }
    for k, v in cal.items():
        f[k] = np.repeat(np.asarray(v, float)[:, None], N, axis=1)
    per = np.tile(np.arange(N), (n_days, 1)).astype(float)
    f["period"] = per
    f["per_sin"] = np.sin(2 * np.pi * per / N)
    f["per_cos"] = np.cos(2 * np.pi * per / N)

    # target: price of D+1 above mean price of D (NaN if price unknown)
    y = np.where(np.isnan(P) | np.isnan(mean_prev[:, None]), np.nan,
                 (P > mean_prev[:, None]).astype(float))

    out = pd.DataFrame({k: v.ravel() for k, v in f.items()}, index=df.index)
    out["day"] = np.repeat(day_index, N)
    out["y_up"] = y.ravel()
    return out


# bookkeeping columns of either table, never model inputs
NON_FEATURES = ("day", "year", "y", "base_yesterday", "base_lastweek", "y_up")


def feature_names(table):
    return [c for c in table.columns if c not in NON_FEATURES]

PRICE_LOG_FEATURES = ("max_over_mean_prev", "level_vs_typical")
PRICE_LOG_DECIMALS = 12


def final_model_inputs(table, columns):
    """Use consistent precision for the two daily log-price features in the final models.

    CPU log1p implementations can differ in the last bit. These two inputs are
    rounded identically in training and inference. The historical simulation uses the raw
    feature table to preserve its published results.
    """
    inputs = table.loc[:, columns].copy()
    for name in PRICE_LOG_FEATURES:
        if name in inputs:
            inputs[name] = inputs[name].round(PRICE_LOG_DECIMALS)
    return inputs


def _table_for_prediction(build, history, weather_next):
    """Feature rows for day D+1 only, built exactly like in training."""
    nxt = pd.DataFrame(np.nan, index=weather_next.index, columns=history.columns)
    nxt[weather_next.columns] = weather_next
    recent = pd.concat([history.iloc[-N * 10:], nxt])     # 10 days is enough for all lags
    return build(recent).iloc[-N:]


def demand_table_for_prediction(history, weather_next):
    """Demand feature rows for day D+1 only, built exactly like in training."""
    return _table_for_prediction(build_demand_table, history, weather_next)


def price_table_for_prediction(history, weather_next):
    """Price feature rows for day D+1 only, built exactly like in training."""
    return _table_for_prediction(build_price_table, history, weather_next)


def check_no_leakage(df, target_day):
    """Features of both tables for target_day must not change when its market data is hidden."""
    days = market_day(df.index)
    target_day = pd.Timestamp(target_day)
    history = df[days < target_day]
    weather_next = df.loc[days == target_day].drop(columns=MARKET_COLS)
    ok = True
    for build in (build_demand_table, build_price_table):
        a = _table_for_prediction(build, history, weather_next)
        full = build(df[(days <= target_day)].iloc[-N * 11:])
        b = full.loc[a.index]
        cols = feature_names(a)
        ok &= np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True)
    return bool(ok)