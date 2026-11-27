# P3: Price direction (classification)

Run from this folder, in the project's Python 3.11 environment (`requirements.txt` versions):

```
python 01_eda_price.py  path/to/nem_weather_halfhourly_2010_2026.csv   # ~5 s
python 02_stage1_models.py path/to/nem_weather_halfhourly_2010_2026.csv  # ~2 min
python 03_recent_window_check.py path/to/nem_weather_halfhourly_2010_2026.csv  # ~20 s
python 04_export_for_p5.py path/to/nem_weather_halfhourly_2010_2026.csv  # ~1 min
python 05_class_balance_analysis.py path/to/nem_weather_halfhourly_2010_2026.csv  # ~20 s (needs 04)
python 06_prediction_plots.py path/to/nem_weather_halfhourly_2010_2026.csv  # ~5 s (needs 04)
python 07_final_model_and_liveweek.py path/to/nem_weather_halfhourly_2010_2026.csv  # ~3 min
python 08_report_figures.py  # ~5 s (needs 02, 05, 07): one-column figures used in the report
```

## Reproducibility note: tied prices and machine-dependent ranks

All P3 numbers in the report were produced on Linux x86-64 (Python 3.11, the pinned
`requirements.txt` versions, an AVX-512 CPU), which matches the marking environment.

`_rank_within_day()` in `price_features.py` ranks the 48 prices of a day with NumPy's
default `argsort`. About half of all days contain tied prices, and the default sort may
order ties differently on CPUs with different SIMD support. On another machine the rank
features (`rank_lag1`, `rank_mean_7d`) can therefore differ for tied half-hours, and price
results may differ by up to a few tenths of a percentage point (for example, P5's frozen
price balanced accuracy is 75.89% versus 75.84% here). The analysis scripts are left
unchanged so that they reproduce the reported numbers. The submitted package
(`p1/features.py`) uses `argsort(kind="stable")`, which orders ties by position on every
machine, so `p1/train.py` rebuilds identical artifacts everywhere.

| File | What it does |
| --- | --- |
| `price_features.py` | `build_table(df)`: one row per half-hour of day D+1, 37 features + target `y_up`. `table_for_prediction(history, weather_next)` gives the same rows for `model.py`. `check_no_leakage()` hides day D+1's market data and checks the features do not change. |
| `p3_models.py` | `fit_model(name, train_table, params)` for `"logreg"` and `"lgbm"`; `predict_up(model, table)`. Lower level; P5 should use `p3_api.py` instead. |
| `p3_api.py` | **Team interface**: `fit(train_df)`, `predict(model, df, start, end)`, `predict_day(...)`. See `HANDOFF_P5.md`. |
| `04_export_for_p5.py` | Exports `outputs/p3_frozen_predictions.parquet` in the team format; determinism and retraining example. |
| `01_eda_price.py` | Class-1 share by year, both baselines by year, spike-day example. |
| `02_stage1_models.py` | Stage 1 grid on 2010-2013 / 2014, refit on 2010-2014, frozen scores 2015-2026, feature importance, predictions parquet. |
| `03_recent_window_check.py` | Frozen vs 3-year sliding window vs all data, scored on Jan-Oct 2026. |
| `05_class_balance_analysis.py` | Recall per class by year, class share vs gain, class_weight on frozen models, post-spike days, accuracy vs balanced accuracy, input shift, class-1 share by half-hour per era, and the per-feature change in the frozen LogReg logit from 2014 to 2025 (`logreg_logit_shift_2025_vs_2014.csv`). |
| `06_prediction_plots.py` | Predicted vs observed for a 2014 validation week and the worst 2025 week; balanced accuracy by time of day. |
| `07_final_model_and_liveweek.py` | Stage 3 training-window choice on Jul 2025-Oct 2026; rolling-origin weekly evaluation for the live-week forecast. |
| `08_report_figures.py` | Figures sized for one column of the report (`outputs/report/`). The report uses `p3_class1_by_period.pdf` (Discussion); the others are kept for reference. |
| `package_demo/` | Early demo package with the price model only (demand placeholder). Superseded by the team package in `p1/`. |
| `P3_CHECKLIST_AND_FINDINGS.md` | What P3 must deliver vs the rubric, findings with numbers, live-week forecast, to-do list. |

`outputs/p3_frozen_predictions.parquet` (for P5, team format): columns
`timestamp, model, y_true, y_pred, c_true, c_pred, c_prob, split` for `lgbm`, `logreg`, `baseline_yesterday`, `baseline_lastweek`; 2014 (`valid`) and 2015-01-01 to 2026-10-31 (`simulation`). Details in `HANDOFF_P5.md`.

Features (all from day D or earlier, plus D+1 weather and calendar):
* price position on day D / D-6 relative to the threshold (z-score, rank, up/down = the baselines)
* 7-day history of each half-hour's position within its own day
* "was day D unusual?" (mean vs median gap, max, share above mean, negative-price share, level vs last week)
* VIC / QLD price position on day D, NSW demand shape on day D
* D+1 weather and its change from day D (temperature, solar); calendar (period, weekday, NSW holidays, season)
