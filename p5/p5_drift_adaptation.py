from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from collections import deque
from types import SimpleNamespace
import json
import warnings
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, LGBMClassifier
import holidays
N_PERIODS = 48
N = N_PERIODS  
COMFORT_LOW, COMFORT_HIGH = 18.0, 22.0 
EPS = 1e-6  

def market_day(index):
    return (index - pd.Timedelta("30min")).normalize()

def to_matrix(df, col):
    return df[col].to_numpy(float).reshape(-1, N)

def lag(a, k):
    out = np.full(a.shape, np.nan, dtype=float)
    out[k:] = a[:-k]
    return out

def _rank_within_day(M):
    return (M.argsort(axis=1).argsort(axis=1)) / (N - 1)

def build_p2_table(df):
    days = market_day(df.index)
    counts = pd.Series(days).value_counts()
    df = df[days.isin(counts[counts == N].index)]
    days = market_day(df.index)
    day_index = pd.DatetimeIndex(days[::N])
    n_days = len(day_index)
    Y = to_matrix(df, "nsw_demand")
    rep = lambda v: np.repeat(np.asarray(v, float)[:, None], N, axis=1)
    f = {}
    f["lag1"] = lag(Y, 1)                                   # same half-hour on day D   (= baseline 1)
    f["lag7"] = lag(Y, 7)                                   # same half-hour on day D-6 (= baseline 2)
    f["lag2"] = lag(Y, 2)
    f["mean7_slot"] = np.nanmean(np.stack([lag(Y, k) for k in range(1, 8)]), axis=0)  # 7-day avg of this half-hour
    f["day_mean_lag1"] = rep(lag(Y.mean(axis=1), 1))       # level of day D
    f["day_max_lag1"] = rep(lag(Y.max(axis=1), 1))
    f["shape_lag1"] = f["lag1"] / f["day_mean_lag1"]        # daily shape of day D (level-free)
    T = to_matrix(df, "syd_temp")
    f["syd_temp"] = T
    f["heat_deg"] = np.clip(COMFORT_LOW - T, 0, None)       # heating need
    f["cool_deg"] = np.clip(T - COMFORT_HIGH, 0, None)      # cooling need
    f["tmax"] = rep(T.max(axis=1))
    f["tmin"] = rep(T.min(axis=1))
    f["dtemp"] = T - lag(T, 1)                             
    f["dtmax"] = rep(T.max(axis=1) - lag(T, 1).max(axis=1))
    for c in ("syd_rh", "syd_cloud", "syd_solar"):
        f[c] = to_matrix(df, c)
    f["dsolar"] = f["syd_solar"] - lag(f["syd_solar"], 1)   
    f["bne_temp"] = to_matrix(df, "bne_temp")
    f["mel_temp"] = to_matrix(df, "mel_temp")  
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
    out["y"] = Y.ravel()                                    
    out["base_yesterday"] = out["lag1"]
    out["base_lastweek"] = out["lag7"]
    return out

def build_p3_table(df):
    days = market_day(df.index)
    counts = pd.Series(days).value_counts()
    df = df[days.isin(counts[counts == N].index)]
    days = market_day(df.index)
    day_index = pd.DatetimeIndex(days[::N])
    n_days = len(day_index)

    P = to_matrix(df, "nsw_price")
    Dm = to_matrix(df, "nsw_demand")
    Pv, Pq = to_matrix(df, "vic_price"), to_matrix(df, "qld_price")
    day_mean = P.mean(axis=1)
    day_std = P.std(axis=1)
    day_median = np.median(P, axis=1)
    day_max = P.max(axis=1)
    rank = _rank_within_day(P)
    up_own = (P > day_mean[:, None]).astype(float)       
    def lag(a, k):
        out = np.full_like(a, np.nan, dtype=float)
        out[k:] = a[:-k]
        return out

    mean_prev = lag(day_mean, 1)                  
    std_prev = lag(day_std, 1)
    med_prev = lag(day_median, 1)
    max_prev = lag(day_max, 1)
    P1, P7 = lag(P, 1), lag(P, 7)                 

    # 7-day median of daily means before D (typical price level)
    dm = pd.Series(day_mean)
    typical_mean = dm.shift(2).rolling(7, min_periods=7).median().to_numpy()
    f = {}
    f["z_lag1"] = (P1 - mean_prev[:, None]) / (std_prev[:, None] + 1.0)
    f["z_lag7"] = (P7 - mean_prev[:, None]) / (std_prev[:, None] + 1.0)
    f["up_lag1"] = (P1 > mean_prev[:, None]).astype(float)          # = baseline 1
    f["up_lag7"] = (P7 > mean_prev[:, None]).astype(float)          # = baseline 2
    f["rank_lag1"] = lag(rank, 1)
    # how often this half-hour was above its own day's mean over the last 7 days
    f["up_share_7d"] = np.nanmean(np.stack([lag(up_own, k) for k in range(1, 8)]), axis=0)
    f["rank_mean_7d"] = np.nanmean(np.stack([lag(rank, k) for k in range(1, 8)]), axis=0)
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
    for name, M in (("vic", Pv), ("qld", Pq)):
        Ml = lag(M, 1)
        m = np.nanmean(Ml, axis=1, keepdims=True)
        s = np.nanstd(Ml, axis=1, keepdims=True)
        f[f"{name}_z_lag1"] = (Ml - m) / (s + 1.0)
    # demand on day D (relative to its own mean -> drift-robust)
    D1 = lag(Dm, 1)
    f["demand_rel_lag1"] = D1 / (np.nanmean(D1, axis=1, keepdims=True) + EPS)
    for city in ("syd", "mel", "bne"):
        T = to_matrix(df, f"{city}_temp")
        S = to_matrix(df, f"{city}_solar")
        f[f"{city}_temp"] = T
        f[f"{city}_dtemp"] = T - lag(T, 1)
        f[f"{city}_dsolar"] = S - lag(S, 1)
        f[f"{city}_dtempmax"] = np.repeat((T.max(1) - lag(T, 1).max(1))[:, None], N, axis=1)
    f["syd_solar"] = to_matrix(df, "syd_solar")
    f["syd_cloud"] = to_matrix(df, "syd_cloud")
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
    y = np.where(np.isnan(P) | np.isnan(mean_prev[:, None]), np.nan,
                 (P > mean_prev[:, None]).astype(float))

    out = pd.DataFrame({k: v.ravel() for k, v in f.items()}, index=df.index)
    out["day"] = np.repeat(day_index, N)
    out["y_up"] = y.ravel()
    return out

P2_NON_FEATURES = ("day", "y", "year", "base_yesterday", "base_lastweek")
P3_NON_FEATURES = ("day", "y_up", "year")

@dataclass
class Dataset:

    days: pd.DatetimeIndex
    times: np.ndarray
    x: dict[str, np.ndarray]
    demand: np.ndarray
    price_up: np.ndarray
    prevmean: np.ndarray
    feature_names: dict[str, list[str]]

def load_features(csv_path: Path) -> Dataset:
    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp")
    required = ["timestamp", "nsw_demand", "nsw_price", "qld_demand",
                "vic_demand", "qld_price", "vic_price", "syd_temp", "syd_rh",
                "syd_cloud", "syd_solar", "mel_temp", "mel_rh", "mel_cloud",
                "mel_solar", "bne_temp", "bne_rh", "bne_cloud", "bne_solar"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing data: {missing}")
    if df[required].isna().any().any():
        raise ValueError("mistake")
    if df["timestamp"].duplicated().any():
        raise ValueError("time overlap")

    df["market_day"] = (df["timestamp"] - pd.Timedelta("30min")).dt.normalize()
    daily_sizes = df.groupby("market_day", sort=True).size()
    if not daily_sizes.eq(N_PERIODS).all():
        raise ValueError(f"day missing: {daily_sizes[daily_sizes.ne(N_PERIODS)].head()}")
    if not daily_sizes.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("day missing")
    nd = len(daily_sizes)
    days = pd.DatetimeIndex(daily_sizes.index)
    raw = df.drop(columns="market_day").set_index("timestamp")
    demand_table = build_p2_table(raw)
    price_table = build_p3_table(raw)
    if not demand_table.index.equals(raw.index) or not price_table.index.equals(raw.index):
        raise AssertionError("P2/P3 feature illegal")
    demand_cols = [c for c in demand_table.columns if c not in P2_NON_FEATURES]
    price_cols = [c for c in price_table.columns if c not in P3_NON_FEATURES]
    if len(demand_cols) != 29 or len(price_cols) != 37:
        raise AssertionError(f"feature illegal: P2={len(demand_cols)}, P3={len(price_cols)}")
    xs = {
        "demand": demand_table[demand_cols].to_numpy(float).reshape(nd, N_PERIODS, -1),
        "price": price_table[price_cols].to_numpy(float).reshape(nd, N_PERIODS, -1),
    }

    demand = demand_table["y"].to_numpy(float).reshape(nd, N_PERIODS)
    price_up = price_table["y_up"].to_numpy(float).reshape(nd, N_PERIODS)
    raw_price = raw["nsw_price"].to_numpy(float).reshape(nd, N_PERIODS)
    prevday_mean = lag(raw_price.mean(axis=1, keepdims=True), 1)
    prevmean = np.repeat(prevday_mean, N_PERIODS, axis=1)

    check = raw_price > prevmean
    if not np.array_equal(price_up[1:].astype(int), check[1:].astype(int)):
        raise AssertionError("P3 feature and label illegal")
    print(f"    checked: Demand={len(demand_cols)}dim, Price={len(price_cols)}dim", flush=True)
    return Dataset(days, raw.index.to_numpy().reshape(nd, N_PERIODS), xs,
                   demand, price_up, prevmean,
                   {"demand": demand_cols, "price": price_cols})

def indices_between(days: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return np.flatnonzero((days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end)))

def metrics_for_day(task: str, truth, pred):
    if task == "demand":
        ape = 100.0 * np.abs(truth - pred) / np.abs(truth)
        ae = np.abs(truth - pred)
        return {"loss": float(ape.mean()), "mape": float(ape.mean()),
                "mae": float(ae.mean()), "ape_sum": float(ape.sum()),
                "abs_sum": float(ae.sum()), "correct": np.nan,
                "n0": np.nan, "n1": np.nan, "hit0": np.nan, "hit1": np.nan}, ape
    correct = (truth == pred).astype(float)
    mask0, mask1 = (truth == 0), (truth == 1)
    return {"loss": 100.0 * (1.0 - float(correct.mean())),
            "mape": np.nan, "mae": np.nan, "ape_sum": np.nan, "abs_sum": np.nan,
            "correct": int(correct.sum()),
            "n0": int(mask0.sum()), "n1": int(mask1.sum()),
            "hit0": int((mask0 & (pred == 0)).sum()),
            "hit1": int((mask1 & (pred == 1)).sum())}, correct

def summarise_metrics(df: pd.DataFrame, period: str) -> pd.DataFrame:
    z = df.copy()
    z["date"] = pd.to_datetime(z["date"])
    if period == "month":
        z["period"] = z["date"].dt.to_period("M").astype(str)
    elif period == "year":
        z["period"] = z["date"].dt.year.astype(str)
    elif period == "overall":
        z["period"] = "overall"
    else:
        raise ValueError(period)
    agg = (z.groupby(["task", "strategy", "window", "period"], as_index=False)
           .agg(days=("date", "size"), n=("n", "sum"),
                ape_sum=("ape_sum", "sum"), abs_sum=("abs_sum", "sum"),
                correct=("correct", "sum"), n0=("n0", "sum"), n1=("n1", "sum"),
                hit0=("hit0", "sum"), hit1=("hit1", "sum"),
                avg_daily_error=("loss", "mean"),
                alarms=("detector_alarm", "sum")))
    agg["MAPE"] = np.where(agg.task == "demand", agg.ape_sum / agg.n, np.nan)
    agg["MAE"] = np.where(agg.task == "demand", agg.abs_sum / agg.n, np.nan)
    agg["Accuracy"] = np.where(agg.task == "price", 100 * agg.correct / agg.n, np.nan)
    recall0 = agg.hit0 / agg.n0.replace(0, np.nan)
    recall1 = agg.hit1 / agg.n1.replace(0, np.nan)
    agg["BalAcc"] = np.where(agg.task == "price",
                             100 * (recall0.fillna(0) + recall1.fillna(0)) /
                             ((agg.n0 > 0).astype(int) + (agg.n1 > 0).astype(int)).replace(0, np.nan),
                             np.nan)
    return agg.drop(columns=["ape_sum", "abs_sum", "correct", "n0", "n1", "hit0", "hit1"])

def bootstrap_monthly_ci(ds: Dataset, task: str, frozen_rows: np.ndarray,
                         sim_days: pd.DatetimeIndex, n_boot: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        months = sim_days.to_period("M")
        results = []
        for month in pd.unique(months):
            block = frozen_rows[months == month]  # shape (days, 48)
            if len(block) == 0:
                continue
            vals = block.reshape(-1)
            ndays, n = len(block), len(vals)
            mean = float(vals.mean())
            s = float(vals.std(ddof=1))
            halfwidth_normal = 1.96 * s / np.sqrt(n)
            daily_means = block.mean(axis=1)
            choices = rng.integers(0, ndays, size=(n_boot, ndays))
            replicates = daily_means[choices].mean(axis=1)
            boot_lo, boot_hi = np.percentile(replicates, [2.5, 97.5])
            if task == "price":
                center, h = 100 * mean, 100 * 1.96 * np.sqrt(mean * (1 - mean) / n)
                hoeffding = 100 * np.sqrt(np.log(2 / .05) / (2 * n))
                records = dict(metric="Accuracy", value=center,
                            independent_low=max(0.0, center - h),
                            independent_high=min(100.0, center + h),
                            hoeffding_low=max(0.0, center - hoeffding),
                            hoeffding_high=min(100.0, center + hoeffding),
                            bootstrap_low=100 * boot_lo, bootstrap_high=100 * boot_hi)
            else:
                records = dict(metric="MAPE", value=mean,
                            independent_low=mean - halfwidth_normal,
                            independent_high=mean + halfwidth_normal,
                            hoeffding_low=np.nan, hoeffding_high=np.nan,
                            bootstrap_low=boot_lo, bootstrap_high=boot_hi)
            results.append({"task": task, "month": str(month), "days": ndays,
                            "half_hours": n, **records})
        return pd.DataFrame(results)

def candidate_params(task: str, fast: bool = False) -> list[dict]:

    if task == "demand":
        return [dict(n_estimators=1000, num_leaves=63, learning_rate=0.05,
                     min_child_samples=100)]
    if task == "price":
        return [dict(n_estimators=500, num_leaves=63, learning_rate=0.03,
                     min_child_samples=200, class_weight="balanced")]
    raise ValueError(task)

def estimator_for(task: str, params: dict, n_jobs: int = 2):

    common = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=MODEL_RANDOM_SEED, n_jobs=n_jobs, verbose=-1, **params)
    if task == "demand":
        return LGBMRegressor(**common)
    if task == "price":
        return LGBMClassifier(**common)
    raise ValueError(task)

def fit_model(ds: Dataset, task: str, first: pd.Timestamp, last: pd.Timestamp,
              params: dict, n_jobs: int = 2):
    selected = (ds.days >= first) & (ds.days <= last)
    ix = np.flatnonzero(selected)
    if len(ix) == 0:
        raise ValueError(f"no enough days: task={task}, {first} to {last}")
    features = ds.x[task][ix].reshape(-1, ds.x[task].shape[-1])
    targets = (ds.demand if task == "demand" else ds.price_up)[ix].reshape(-1)
    valid = np.isfinite(targets) & np.isfinite(features).all(axis=1)
    if not valid.any():
        raise ValueError(f"feature useless：{first}to{last}")
    xx = pd.DataFrame(features[valid], columns=ds.feature_names[task])
    yy = targets[valid].astype(int if task == "price" else float)
    if task == "price" and len(np.unique(yy)) < 2:
        raise ValueError("Price only one class")
    model = estimator_for(task, params, n_jobs)
    model.fit(xx, yy)
    return model

def predict_day(model, ds: Dataset, task: str, day_idx: int):
    xx = pd.DataFrame(ds.x[task][day_idx], columns=ds.feature_names[task])
    if task == "price":
        prob = model.predict_proba(xx)[:, 1]
        return (prob >= 0.5).astype(np.int8)
    return np.asarray(model.predict(xx), dtype=np.float64)

def validate_params(ds: Dataset, task: str, args):
    vidx = indices_between(ds.days, "2014-01-01", "2014-12-31")
    if len(vidx) != 365:
        raise ValueError("2014val data not complete365天")
    params = candidate_params(task, args.fast)[0]
    model = fit_model(ds, task, pd.Timestamp("2010-01-01"),
                      pd.Timestamp("2013-12-31"), params, args.n_jobs)
    xx = pd.DataFrame(ds.x[task][vidx].reshape(-1, ds.x[task].shape[-1]),
                      columns=ds.feature_names[task])
    if task == "price":
        prob = model.predict_proba(xx)[:, 1]
        pred = (prob >= 0.5).astype(np.int8)
    else:
        pred = model.predict(xx)
    truth = (ds.demand if task == "demand" else ds.price_up)[vidx].reshape(-1)
    if task == "demand":
        primary = float(np.mean(np.abs(truth - pred) / np.abs(truth)) * 100)
    else:
        recalls = [np.mean(pred[truth == c] == c) for c in (0, 1)]
        primary = float(np.mean(recalls) * 100)
    trial = dict(task=task, candidate=0, params=json.dumps(params),
                 selection_metric="MAPE" if task == "demand" else "BalancedAccuracy",
                 validation_score=primary)
    print(f"    {task}：P2/P3delected parameter，2014 val score={primary:.3f}", flush=True)
    pred14 = np.asarray(pred).reshape(-1, 48)
    losses, validation_rows = [], []
    for j, i in enumerate(vidx):
        actual = ds.demand[i] if task == "demand" else ds.price_up[i]
        met, _ = metrics_for_day(task, actual, pred14[j])
        losses.append(met["loss"])
        validation_rows.append({"task": task, "date": ds.days[i], **met})
    return params, [trial], np.asarray(losses), validation_rows

def threshold_from_validation(daily_losses: np.ndarray,
                              recent: int = 30, reference: int = 90,
                              quantile: float = .95) -> tuple[float, int]:

    scores = []
    for end in range(recent + reference, len(daily_losses) + 1):
        w = daily_losses[end - recent - reference:end]
        scores.append(float(w[-recent:].mean() - w[:reference].mean()))
    if not scores:
        raise ValueError("atleast 121 days to valuate")
    return max(0.0, float(np.quantile(scores, quantile))), len(scores)

class RollingErrorDetector:
    def __init__(self, threshold: float, recent: int, reference: int, consecutive: int):
        self.threshold = threshold
        self.recent = recent
        self.reference = reference
        self.consecutive = consecutive
        self.errors: deque[float] = deque(maxlen=recent + reference)
        self.strikes = 0

    def reset(self):
        self.errors.clear()
        self.strikes = 0
    def update(self, error: float) -> tuple[float, bool]:
        self.errors.append(float(error))
        if len(self.errors) < self.recent + self.reference:
            return np.nan, False
        a = np.asarray(self.errors, dtype=float)
        score = float(a[-self.recent:].mean() - a[:self.reference].mean())
        self.strikes = self.strikes + 1 if score > self.threshold else 0
        alert = self.strikes >= self.consecutive
        if alert:
            self.strikes = 0 
        return score, alert
    
def train_window(ds: Dataset, policy: str, day: pd.Timestamp, cfg) -> tuple[pd.Timestamp, pd.Timestamp]:
    if policy == "all":
        first = pd.Timestamp("2010-01-01")
    elif policy == "mid":
        first = pd.Timestamp(cfg.mid_start)
    elif policy == "recent":
        first = max(pd.Timestamp("2010-01-01"), day - pd.Timedelta(days=cfg.recent_days - 1))
    else:
        raise ValueError(policy)
    return first, day

def run_one(ds: Dataset, task: str, strategy: str, policy: str,
            initial_model, threshold: float, cfg) -> tuple[pd.DataFrame, list, list, np.ndarray | None]:
    model = initial_model
    detector = RollingErrorDetector(threshold, cfg.recent, cfg.reference, cfg.consecutive)
    ix = indices_between(ds.days, cfg.start, cfg.end)
    if not len(ix):
        raise ValueError("Simulation date range contains no days")
    periodic_dates = {pd.Timestamp(f"{year}-12-31") for year in
                    range(2015 + cfg.periodic_years - 1, 2027, cfg.periodic_years)}
    daily, retrains, alarms = [], [], []
    frozen_vectors = [] if strategy == "frozen" else None
    pred_matrix = np.empty((len(ix), 48), dtype=float if task == "demand" else np.int8) if cfg.save_predictions else None
    count = 0
    print(f"  {task:6s} {strategy:8s} {policy:6s}  {len(ix)} days", flush=True)
    for pos, i in enumerate(ix):
        day = ds.days[i]
        pred = predict_day(model, ds, task, int(i))
        if pred_matrix is not None:
            pred_matrix[pos] = pred
        truth = ds.demand[i] if task == "demand" else ds.price_up[i]
        metrics, per_halfhour = metrics_for_day(task, truth, pred)
        score, alarm = detector.update(metrics["loss"])
        daily.append({"task": task, "strategy": strategy, "window": policy,
                    "date": day, "n": 48, "retrain_count_before": count,
                    "drift_score": score, "threshold": threshold,
                    "detector_alarm": bool(alarm), **metrics})
        if frozen_vectors is not None:
            frozen_vectors.append(per_halfhour)
        if alarm:
            alarms.append({"task": task, "strategy": strategy, "window": policy,
                            "date": day, "score": score, "threshold": threshold,
                            "action": ("observe_only" if strategy == "frozen" else
                                        "not_used" if strategy == "periodic" else
                                        "budget_exhausted" if count >= cfg.max_retrains else
                                        "candidate_retrain")})
        requested = ((strategy == "drift" and alarm) or
                    (strategy == "periodic" and day in periodic_dates))
        if not requested or count >= cfg.max_retrains or pos == len(ix)-1:
            continue
        first, last = train_window(ds, policy, day, cfg)
        train_day_count = int(((ds.days >= first) & (ds.days <= last)).sum())
        if train_day_count < cfg.min_train_days:
            retrains.append({"task": task, "strategy": strategy, "window": policy,
                            "date": day, "train_start": first, "train_end": last,
                            "train_days": train_day_count, "executed": False,
                            "reason": "not_enough_training_days"})
            continue
        model = fit_model(ds, task, first, last, cfg.selected_params[task], cfg.n_jobs)
        count += 1
        retrains.append({"task": task, "strategy": strategy, "window": policy,
                        "date": day, "effective_from": day + pd.Timedelta(days=1),
                        "train_start": first, "train_end": last,
                        "train_days": train_day_count, "executed": True,
                        "retrain_number": count})
        detector.reset()
    if count > cfg.max_retrains:
        raise AssertionError("Retrain budget was exceeded")
    vectors = np.vstack(frozen_vectors) if frozen_vectors is not None else None
    if pred_matrix is not None:
        dest = cfg.out + "/predictions"
        dest.mkdir(parents=True, exist_ok=True)
        truth_mat = (ds.demand if task == "demand" else ds.price_up)[ix]
        flattened = {
            "timestamp": ds.times[ix].reshape(-1),
            "market_day": np.repeat(ds.days[ix].to_numpy(), 48),
            "task": task, "model": "LightGBM",
            "strategy": strategy, "window": policy,
            "y_true": truth_mat.reshape(-1) if task == "demand" else np.nan,
            "y_pred": pred_matrix.reshape(-1) if task == "demand" else np.nan,
            "c_true": truth_mat.reshape(-1) if task == "price" else np.nan,
            "c_pred": pred_matrix.reshape(-1) if task == "price" else np.nan,
        }
        part = pd.DataFrame(flattened)
        stem = f"{task}_{strategy}_{policy}"
        try:
            import pyarrow  
            part.to_parquet(dest / f"{stem}.parquet", index=False)
        except ImportError:
            part.to_csv(dest / f"{stem}.csv.gz", index=False, compression="gzip")
    return pd.DataFrame(daily), retrains, alarms, vectors

def plot_results(out: Path, monthly: pd.DataFrame, summary: pd.DataFrame,
                 ci: pd.DataFrame, alerts: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots = Path(out) / "figures"
    plots.mkdir(parents=True, exist_ok=True)
    for task in ("demand", "price"):
        frozen_ci = ci[ci.task == task].copy()
        if len(frozen_ci):
            x = pd.to_datetime(frozen_ci.month + "-01")
            fig, ax = plt.subplots(figsize=(14, 4))
            ax.plot(x, frozen_ci.value, lw=1.3, label="Frozen monthly metric")
            ax.fill_between(x, frozen_ci.bootstrap_low, frozen_ci.bootstrap_high,
                            alpha=.22, label="95% day-block bootstrap CI")
            ax.plot(x, frozen_ci.independent_low, lw=.5, alpha=.6, ls=":")
            ax.plot(x, frozen_ci.independent_high, lw=.5, alpha=.6, ls=":",
                    label="Half-hour normal CI bounds")
            ax.set_ylabel("MAPE (%)" if task == "demand" else "Accuracy (%)")
            ax.set_xlabel("Calendar month")
            ax.set_title(f"{task} | frozen monthly performance and confidence intervals")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(plots / f"{task}_frozen_monthly_ci.png", dpi=165)
            plt.close(fig)

        sub = summary[summary.task == task].copy()
        if len(sub):
            metric = "MAPE" if task == "demand" else "BalAcc"
            fig, ax = plt.subplots(figsize=(10, 5))
            for _, r in sub.iterrows():
                label = f"{r['strategy']}_{r['window']}"
                ax.scatter(r.retrains, r[metric], s=60)
                ax.annotate(label, (r.retrains, r[metric]), xytext=(4, 5),
                            textcoords="offset points", fontsize=8)
            ax.set_xlabel("Number of retrains")
            ax.set_ylabel("MAPE (%) - lower is better" if task == "demand" else
                          "Balanced accuracy (%) - higher is better")
            ax.set_title(f"{task} | accuracy vs. retraining budget")
            fig.tight_layout()
            fig.savefig(plots / f"{task}_accuracy_vs_retrains.png", dpi=165)
            plt.close(fig)
        af = alerts[(alerts.task == task) & (alerts.strategy == "frozen")]
        fz = monthly[(monthly.task == task) & (monthly.strategy == "frozen")]
        if len(fz) and len(af):
            fig, ax = plt.subplots(figsize=(14, 4))
            xs = pd.to_datetime(fz.period + "-01")
            ys = fz.MAPE if task == "demand" else 100 - fz.Accuracy
            ax.plot(xs, ys, label="Frozen monthly loss")
            for j, stamp in enumerate(pd.to_datetime(af.date)):
                ax.axvline(stamp, ls="--", alpha=.22,
                           label="Error-drift alert" if j == 0 else None)
            ax.set_ylabel("MAPE (%)" if task == "demand" else "Error rate (%)")
            ax.set_title(f"{task} | frozen model drift alerts vs monthly error")
            ax.legend()
            fig.tight_layout()
            fig.savefig(plots / f"{task}_error_drift_alerts.png", dpi=165)
            plt.close(fig)
        task_month = monthly[monthly.task == task].copy()
        if not task_month.empty:
            fig, ax = plt.subplots(figsize=(15, 5))
            for (strategy, window), part in task_month.groupby(["strategy", "window"]):
                part = part.sort_values("period")
                xx = pd.to_datetime(part.period + "-01")
                yy = part.MAPE if task == "demand" else part.BalAcc
                ax.plot(xx, yy, lw=1.05 if strategy != "frozen" else 1.8,
                        alpha=.77, label=f"{strategy}/{window}")
            ax.set_ylabel("MAPE (%) lower better" if task == "demand" else
                          "Balanced Accuracy (%) higher better")
            ax.set_xlabel("Market month")
            ax.set_title(f"{task} | Seven strategies: monthly performance")
            ax.legend(ncol=4, fontsize=8)
            fig.tight_layout()
            fig.savefig(plots / f"{task}_seven_strategies_monthly.png", dpi=165)
            plt.close(fig)

DATA_FILE = "data/nem_weather_halfhourly_2010_2026.csv"
OUTPUT_DIR = "p5/results"
QUICK_TEST = False
START_DATE = "2015-01-01"
END_DATE = "2026-10-31"
RECENT_ERROR_DAYS = 30
REFERENCE_ERROR_DAYS = 90
CONSECUTIVE_ALERT_DAYS = 3
THRESHOLD_QUANTILE = 0.90 
MAX_RETRAINS = 6
PERIODIC_YEARS = 2
MID_START_DATE = "2015-01-01"
RECENT_TRAIN_DAYS = 1095  
MIN_TRAIN_DAYS = 120
MODEL_RANDOM_SEED = 0
RANDOM_SEED = 42
N_BOOTSTRAP = 1000         
LIGHTGBM_THREADS = 2
SAVE_PREDICTIONS = False  
MAKE_PLOTS = True

def main():
    if MAX_RETRAINS > 6 or MAX_RETRAINS < 0:
        raise ValueError("almost six training models 6 次")
    if N_BOOTSTRAP < 1000:
        raise ValueError("Bootstrap atleast 1000 step")
    cfg = SimpleNamespace(
        start=START_DATE,
        end="2015-06-30" if QUICK_TEST else END_DATE,
        recent=RECENT_ERROR_DAYS,
        reference=REFERENCE_ERROR_DAYS,
        consecutive=CONSECUTIVE_ALERT_DAYS,
        threshold_quantile=THRESHOLD_QUANTILE,
        fast=QUICK_TEST,
        max_retrains=MAX_RETRAINS,
        periodic_years=PERIODIC_YEARS,
        mid_start=MID_START_DATE,
        recent_days=RECENT_TRAIN_DAYS,
        min_train_days=MIN_TRAIN_DAYS,
        n_boot=N_BOOTSTRAP,
        seed=RANDOM_SEED,
        n_jobs=LIGHTGBM_THREADS,
        save_predictions=SAVE_PREDICTIONS,
        out=OUTPUT_DIR + "/quick_test" if QUICK_TEST else OUTPUT_DIR + "/full_run",
        selected_params={}
    )
    from pathlib import Path      
    out_path = Path(cfg.out)
    out_path.mkdir(parents=True, exist_ok=True)
    print("【1/5】loading CSV, peocess feature")
    ds = load_features(DATA_FILE)
    if ds.days.min() > pd.Timestamp("2010-01-01") or ds.days.max() < pd.Timestamp(cfg.end):
        raise ValueError("lack data")

    print("【2/5】2010–2013 training，2014 val；retraining with 2010–2014")
    initial_models = {}
    thresholds = {}
    selection_records = []
    validation_records = []
    for task in ("demand", "price"):
        params, trials, daily_loss_2014, validation_days = validate_params(ds, task, cfg)
        cfg.selected_params[task] = params
        selection_records.extend(trials)
        validation_records.extend(validation_days)

        threshold, score_count = threshold_from_validation(
            daily_loss_2014, cfg.recent, cfg.reference, cfg.threshold_quantile)
        thresholds[task] = threshold
        print(f"  {task} parameters {params}threshold {threshold:.4f}，score {score_count}")

        initial_models[task] = fit_model(ds, task,
                                        pd.Timestamp("2010-01-01"),
                                        pd.Timestamp("2014-12-31"),
                                        params, cfg.n_jobs)

    pd.DataFrame(selection_records).to_csv(cfg.out + "/model_selection_2014.csv", index=False)
    pd.DataFrame(validation_records).to_csv(cfg.out + "/validation_2014_daily.csv", index=False)
    print("【3/5】 Frozen + Drift×3win + Periodic×3win")
    daily_tables = []
    retrain_logs = []
    alarm_logs = []
    frozen_ci_tables = []
    cases = [("frozen", "none")]
    cases += [(s, w) for s in ("drift", "periodic")
              for w in ("all", "mid", "recent")]
    for task in ("demand", "price"):
        for strategy, window in cases:
            daily, retrains, alarms, frozen_halfhour = run_one(
                ds, task, strategy, window,
                initial_models[task], thresholds[task], cfg)
            daily_tables.append(daily)
            retrain_logs.extend(retrains)
            alarm_logs.extend(alarms)
            if frozen_halfhour is not None:
                frozen_ci_tables.append(bootstrap_monthly_ci(
                    ds, task, frozen_halfhour, pd.DatetimeIndex(daily["date"]),
                    cfg.n_boot, cfg.seed))
    print("【4/5】metrics and 95% CI")
    all_daily = pd.concat(daily_tables, ignore_index=True)
    monthly = summarise_metrics(all_daily, "month")
    yearly = summarise_metrics(all_daily, "year")
    overall = summarise_metrics(all_daily, "overall")
    summary = overall.copy()
    summary["retrains"] = [
        sum(1 for event in retrain_logs
            if event.get("executed") and event["task"] == row.task
            and event["strategy"] == row.strategy and event["window"] == row.window)
        for row in summary.itertuples()
    ]
    if (summary["retrains"] > MAX_RETRAINS).any():
        raise AssertionError("retraining overload")
    ci = pd.concat(frozen_ci_tables, ignore_index=True)
    alarms = pd.DataFrame(alarm_logs, columns=[
        "task", "strategy", "window", "date", "score", "threshold", "action"])
    retrains = pd.DataFrame(retrain_logs, columns=[
        "task", "strategy", "window", "date", "train_start", "train_end",
        "train_days", "executed", "reason", "effective_from", "retrain_number"])
    all_daily.to_csv(cfg.out + "/daily_metrics.csv.gz", index=False, compression="gzip")
    monthly.to_csv(cfg.out + "/monthly_metrics.csv", index=False)
    yearly.to_csv(cfg.out + "/yearly_metrics.csv", index=False)
    summary.to_csv(cfg.out + "/strategy_summary.csv", index=False)
    retrains.to_csv(cfg.out + "/retrain_log.csv", index=False)
    alarms.to_csv(cfg.out + "/drift_alert_log.csv", index=False)
    ci.to_csv(cfg.out + "/frozen_monthly_95ci.csv", index=False)
    record = {
        "selected_lightgbm_params": cfg.selected_params,
        "model_random_seed": MODEL_RANDOM_SEED,
        "bootstrap_random_seed": RANDOM_SEED,
        "drift_thresholds_calibrated_on_2014": thresholds,
        "simulation_start": cfg.start,
        "simulation_end": cfg.end,
        "retrain_maximum": MAX_RETRAINS,
        "periodic_every_n_years": PERIODIC_YEARS,
        "three_windows": ["all=2010-until", "mid=2015-until", "recent=recent 1095days"],
        "features_by_task": ds.feature_names,
        "validation_note": "threshold 2014；2015+ history not foe val。"
    }
    out_write = Path(cfg.out + "/settings_used.json")
    out_write.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print("【5/5】finally finished")
    if MAKE_PLOTS:
        plot_results(cfg.out, monthly, summary, ci, alarms)
    view_cols = ["task", "strategy", "window", "retrains", "MAPE", "MAE", "Accuracy", "BalAcc"]
    print(summary[view_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("results are saved in the：", cfg.out)

if __name__ == "__main__":
    main()