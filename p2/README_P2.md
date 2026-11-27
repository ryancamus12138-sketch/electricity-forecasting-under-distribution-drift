# P2: Demand (regression)

Run from this folder, in the project's Python 3.11 environment (`requirements.txt` versions), in this order:

```
python check.py                        path/to/nem_weather_halfhourly_2010_2026.csv   # leakage check, ~10 s
python 02_stage1_models.py             path/to/nem_weather_halfhourly_2010_2026.csv   # ~3 min
python 03_recent_window_check.py       path/to/nem_weather_halfhourly_2010_2026.csv   # ~2 min
python 04_analysis.py                  path/to/nem_weather_halfhourly_2010_2026.csv   # ~1 min (needs 02)
python 05_final_model_and_liveweek.py  path/to/nem_weather_halfhourly_2010_2026.csv   # ~5 min (needs 03)
```

| File | What it does |
| --- | --- |
| `demand_features.py` | `build_table(df)`: one row per half-hour of day D+1, 29 features + target `y` (NSW demand) + both baselines. `table_for_prediction(history, weather_next)` gives the same rows for `model.py`. `check_no_leakage()` hides day D+1's market data and checks the features do not change. |
| `p2_models.py` | `make_model(name, cols, params)` for `"ridge"` and `"lgbm"`; hyper-parameters read from `outputs/best_params.json`. |
| `p2_api.py` | **Team interface** (same shape as `p3_api.py`): `fit(train_df)`, `predict(model, df, start, end)`, `predict_day(model, history, weather_next)`. See `HANDOFF_P5.md`. |
| `02_stage1_models.py` | Stage 1 grid on 2010-2013 / 2014, refit on 2010-2014, frozen scores 2015-2026, feature importance (`feature_importance.csv`), `p2_frozen_predictions.parquet` for P5. |
| `03_recent_window_check.py` | Stage 3: frozen vs 1/2/3/5-year windows vs all data (with and without recency weighting), trained up to 2025-06-30, scored on 2025-07 .. 2026-10. |
| `04_analysis.py` | Predicted vs observed weeks; error and bias by time of day (2015-16 vs 2024-26); MAPE / MAE / bias by year and by month; feature-group ablation on 2014; VIC/QLD demand check on 2014 (`other_states.csv`); numbers quoted in the report (`midday_summary.csv`, `months_lgbm_worse_than_yesterday.csv`, monthly MAE). |
| `05_final_model_and_liveweek.py` | Final model settings (`final_config.json`) and the live-week forecast: rolling-origin weekly MAPE and I over 2023-2026 with a 5-week gap. |

Features (all market data from day D or earlier, plus D+1 weather and calendar):
* lagged demand: same half-hour on D and D-6 (= the two baselines), D-1, 7-day mean of the half-hour, level and shape of day D
* D+1 Sydney weather: temperature, heating / cooling degrees (below 18 / above 22 deg C), daily max / min, change from day D, humidity, cloud, solar radiation and its change; Brisbane and Melbourne temperature
* calendar: half-hour (and sin/cos), weekday, NSW public holiday, weekend-or-holiday on D+1 and on D, day of year (sin/cos)
