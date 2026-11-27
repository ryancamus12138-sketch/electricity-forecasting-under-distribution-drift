# P2 (demand) → P5 / P1 handoff notes

Status: **complete** (Stage 1, frozen predictions, Stage 3 window choice and the live-week forecast are all done). The interface has exactly the same shape as P3's `p3_api.py`, so the same code can run both tasks.
All code runs on Python 3.11 with the versions in `requirements.txt`.

---

## 1. Training and prediction interface (`p2_api.py`)

```python
from p2_api import load_csv, fit, predict

df = load_csv("nem_weather_halfhourly_2010_2026.csv")    # same as harness/dayahead.load_dataset

# training: pass raw rows of the CSV (any period)
model = fit(df.loc[:"2015-01-01 00:00"], model_name="lgbm")   # 2010-2014 -> frozen model

# prediction: the 48 half-hours of every day from start to end
out = predict(model, df, start="2015-01-01", end="2026-10-31")
# columns: timestamp, model, y_true, y_pred, c_true, c_pred, c_prob   (c_* are NaN, sorted by timestamp)
```

| Function | Description |
|---|---|
| `fit(train_df, model_name="lgbm", params=None, seed=0, train_start=None, halflife_days=None)` | `model_name`: `"lgbm"` (**selected model**) or `"ridge"`. `params=None` uses the hyper-parameters chosen on 2014 (`outputs/best_params.json`). `halflife_days` is optional recency weighting. The scaler, one-hot encoder and model all live inside the returned object, so **one call to fit = one retraining**. |
| `predict(model, df, start, end, label=None)` | Each day's features use only market data from earlier days plus that day's weather and calendar, so there is no leakage. `label` renames the `model` column (e.g. `"lgbm_window2y"`). |
| `predict_day(model, history, weather_next)` | For P1's `Forecaster.predict`: returns 48 demand values (MW); inputs have the same format as the harness. |

**Retraining example (retrain at the end of 2022-12-31 on the last 3 years, in effect from 2023-01-01):**

```python
window = df.loc["2019-12-22":"2023-01-01 00:00"]       # 10 extra days so the first day of the window has full lag features
m = fit(window, "lgbm", train_start="2020-01-01")
out = predict(m, df, "2023-01-01", "2023-12-31", label="lgbm_window3y")
```

- A retraining at the end of day D may only use data up to day D: `df.loc[:"<D+1> 00:00"]` (the 00:00 interval belongs to day D).
- Run time: LightGBM fits on 3 years of data in a few seconds to about 15 s; Ridge in under 1 s.

## 2. Dependencies

- Files needed: `demand_features.py` (features), `p2_models.py` (models and hyper-parameters), `p2_api.py` (interface) and `outputs/best_params.json`, in the same folder.
- Packages: `numpy`, `pandas`, `scikit-learn`, `lightgbm`, `holidays` (versions as in `requirements.txt`). On macOS, LightGBM needs `conda install -c conda-forge llvm-openmp`.
- **Does not depend on P1's `features.py`**: P2 has its own `demand_features.build_table()`. Days are split exactly as in P3 and the harness (timestamp minus 30 minutes, then the date).
- 29 features, listed in `README_P2.md`.

## 3. Frozen model predictions

File: `outputs/p2_frozen_predictions.parquet`

| Column | Description |
|---|---|
| `timestamp` | **End** of the half-hour interval (same as the harness) |
| `model` | `lgbm`, `ridge`, `baseline_yesterday`, `baseline_lastweek` |
| `y_true`, `y_pred` | NSW demand (MW) |
| `c_true`, `c_pred`, `c_prob` | NaN (price direction is P3's task) |
| `split` | `valid`: 2014, models trained on 2010-2013 only; `simulation`: 2015-01-01 to 2026-10-31, models refit on 2010-2014 (frozen) |

Sorted by `timestamp, model`. Each model has 17,520 valid rows and 207,456 simulation rows (4,322 days × 48), matching P3's rows one to one.

Check (MAPE %):

| | 2014 valid | 2015-2026 simulation |
|---|---|---|
| baseline_yesterday | 4.935 | 6.15 |
| baseline_lastweek | 4.934 | 7.42 |
| ridge | 3.216 | 5.20 |
| **lgbm** | **1.989** | **4.12** |

By year (`outputs/frozen_by_year.csv`): frozen lgbm rises from 2.05% in 2015 to 7.42% in 2025; ridge is close to baseline_yesterday from 2023 and worse in 2025 (8.12 vs 8.07). This is evidence of degradation.

## 4. Experimental setup

| Item | Setting |
|---|---|
| Target | `y = NSW demand of D+1, half-hour t` (MW) |
| Stage 1 training | 2010-01-08 to 2013-12-31 (the first 7 days have no lag features and are dropped) |
| Stage 1 validation | 2014-01-01 to 2014-12-31; hyper-parameters chosen by **MAPE** |
| Frozen models | chosen hyper-parameters refit on 2010-2014 |
| Simulation | 2015-01-01 to 2026-10-31, no updates |
| LightGBM hyper-parameters | `n_estimators=1000, num_leaves=63, learning_rate=0.05, min_child_samples=100, subsample=0.8 (subsample_freq=1), colsample_bytree=0.8` |
| Ridge hyper-parameters | `alpha=100`; numeric features `StandardScaler`, `period` and `dow` one-hot encoded |
| Random seed | LightGBM `random_state=0` (change with `fit(seed=...)`); Ridge is deterministic |
| Tuning grid | ridge: alpha ∈ {0.1, 1, 10, 100, 1000, 3000, 10000}; lgbm: n_estimators ∈ {300, 600, 1000} × num_leaves ∈ {31, 63, 127} (all results in `outputs/stage1_grid.csv`) |
| Missing values | The dataset has no missing values. Only the first 7 days have undefined lag features; these rows are dropped for training. LightGBM handles NaN natively; Ridge fills with column means as a safeguard at prediction time (never triggered after early January 2010). |
| Leakage check | `demand_features.check_no_leakage()`: features are unchanged when day D+1's market data is hidden (verified on 2014-06-02, 2020-12-25, 2026-10-31); both baselines match `harness/dayahead.baseline` value by value |

## 5. For P1: final demand model

**Final setting: LightGBM, last 2 years (2024-11-01 to 2026-10-31), hyper-parameters as above, seed 0**, see `outputs/final_config.json`.
Window chosen in `03_recent_window_check.py`: every candidate trained on data up to 2025-06-30 and scored on 2025-07 to 2026-10 (baseline MAPE 7.62%):
frozen 7.29% → 1 year 3.69% / **2 years 3.53%** / 3 years 3.58% / 5 years 3.62% / all data 3.75%.

In `train.py`: train with `p2_api.fit(...)` up to 2026-10-31 following `final_config.json`, and save with `joblib.dump`.
In `model.py`: `p2_api.predict_day(model, history, weather_next)` gives the 48 demand values.
Recommended safeguard: replace any non-finite value, or any value outside (0, 20000), with the same half-hour yesterday (the spec counts a day with invalid output as failed).

## 6. For P5: results useful for adaptation

- Retraining on recent data alone gives a large improvement: frozen scores 7.29% on 2025-07 to 2026-10, and the last 2 years up to 2025-06-30 score 3.53% (`outputs/window_choice.csv`).
- Recency weighting (`halflife_days=365`) on all data gives 3.66%, close to the 1-2 year windows, and can be used as one adaptation strategy.
- The frozen model degrades mainly at midday: in 2024-2026 it over-predicts by 817 MW on average between 11:00 and 14:30 (126 MW in 2015-2016), see `outputs/error_by_period_era.png`. This can be compared with the error-based detector.
