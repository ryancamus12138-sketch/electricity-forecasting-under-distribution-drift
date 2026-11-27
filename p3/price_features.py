"""P3 price-direction features: one row per half-hour of target day D+1.

Leakage rule: every feature for target day k uses
  * market data (prices, demand) from days <= k-1 only, and
  * weather of day k (allowed by the spec) and calendar information.
`check_no_leakage()` below verifies this by blanking day k's market data.

The same function works for training (full CSV) and for prediction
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


def market_day(index):
    """Same convention as harness/dayahead.py: timestamp marks the END of the interval."""
    return (index - pd.Timedelta("30min")).normalize()


def to_matrix(df, col):
    """(n_days, 48) array of one column; assumes whole days in order."""
    return df[col].to_numpy(float).reshape(-1, N)


def _rank_within_day(M):
    """Percentile rank (0..1) of each half-hour within its own day.

    Note: the default argsort may order tied prices differently on CPUs with different
    SIMD support, so rank features can differ slightly across machines. The analysis keeps
    the default to reproduce the reported numbers; the submitted package (p1/features.py)
    uses kind="stable" so that its artifacts are identical on every machine.
    """
    return (M.argsort(axis=1).argsort(axis=1)) / (N - 1)


def build_table(df):
    """Return a DataFrame indexed by timestamp (half-hours of target days) with
    feature columns, 'day', 'period' and target 'y_up' (NaN when not known).

    df: whole days, in order, same columns as the released CSV.
    """
    # keep whole market days only (a plain df.loc["2020-01-01":...] slice starts with the
    # 00:00 interval of the previous day, which would break the 48-per-day layout)
    days = market_day(df.index)
    counts = pd.Series(days).value_counts()
    df = df[days.isin(counts[counts == N].index)]
    days = market_day(df.index)
    day_index = pd.DatetimeIndex(days[::N])
    n_days = len(day_index)

    P = to_matrix(df, "nsw_price")
    Dm = to_matrix(df, "nsw_demand")
    Pv, Pq = to_matrix(df, "vic_price"), to_matrix(df, "qld_price")

    # ---- statistics of each day (used later, shifted by >= 1 day) ----
    day_mean = P.mean(axis=1)
    day_std = P.std(axis=1)
    day_median = np.median(P, axis=1)
    day_max = P.max(axis=1)
    rank = _rank_within_day(P)
    up_own = (P > day_mean[:, None]).astype(float)       # above its own day's mean

    def lag(a, k):
        """Value of array a from k days before (axis 0); NaN-padded."""
        out = np.full_like(a, np.nan, dtype=float)
        out[k:] = a[:-k]
        return out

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


NON_FEATURES = ("day", "y_up", "year")   # bookkeeping columns, never model inputs


def feature_names(table):
    return [c for c in table.columns if c not in NON_FEATURES]


def table_for_prediction(history, weather_next):
    """Feature rows for day D+1 only, built exactly like in training."""
    nxt = pd.DataFrame(np.nan, index=weather_next.index, columns=history.columns)
    nxt[weather_next.columns] = weather_next
    recent = pd.concat([history.iloc[-N * 10:], nxt])     # 10 days is enough for all lags
    return build_table(recent).iloc[-N:]


def check_no_leakage(df, target_day):
    """Features for target_day must not change when its market data is hidden."""
    days = market_day(df.index)
    target_day = pd.Timestamp(target_day)
    history = df[days < target_day]
    weather_next = df.loc[days == target_day].drop(columns=MARKET_COLS)
    a = table_for_prediction(history, weather_next)
    full = build_table(df[(days <= target_day)].iloc[-N * 11:])
    b = full.loc[a.index]
    cols = feature_names(a)
    return np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True)
