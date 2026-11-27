# COMP9417 26T3 Group Project: Electricity Demand and Price Direction Forecasting under Drift

This repository contains all code used to produce the results in our report and the
final model package. Each folder belongs to one part of the work; `p2/` to `p5/` have their
own README with more detail, and `p1/` is described in Section 3 below.

| Folder | Content | Report sections |
| --- | --- | --- |
| `p1/` | Final model package (`model.py`, `train.py`, `features.py`, `artifacts/`) submitted as `submission.zip` | III-A, V |
| `p2/` | Demand regression: Ridge and LightGBM, Stage 1-3, live-week forecast for demand | III-B, IV-A, IV-B, IV-C, V-A, VI-A |
| `p3/` | Price-direction classification: Logistic Regression and LightGBM, Stage 1-3, live-week forecast for price | III-C, IV-A, IV-B, IV-C, V-B, VI-A |
| `p4/` | Day-type analysis (PCA + k-means) and the input-based drift detector | II-B, III-D, IV-D (input detection), VI-B |
| `p5/` | Monthly confidence intervals, error-based drift detector and adaptation strategies | III-D, III-E, IV-C, IV-D, IV-E, VI-B |

## 1. Environment

Python 3.11 with the exact library versions of the project kit (PyTorch is not used):

```
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt   # requirements.txt from the project kit
```

## 2. Data

The released file is not included. Place it at

```
data/nem_weather_halfhourly_2010_2026.csv
```

in the repository root. Scripts in `p1/`, `p2/` and `p3/` take the CSV path as their
first argument; `p4/` and `p5/` read it from a fixed location, as shown below. No other
data is used (calendar features use the `holidays` package only).

## 3. Reproducing the results

All seeds are fixed. Commands are written for macOS/Linux and run from the repository
root unless a `cd` is shown; on Windows use `copy` instead of `cp`.

**P2: demand** (about 15 minutes)
```
cd p2
python check.py                       ../data/nem_weather_halfhourly_2010_2026.csv   # leakage check
python 02_stage1_models.py            ../data/nem_weather_halfhourly_2010_2026.csv
python 03_recent_window_check.py      ../data/nem_weather_halfhourly_2010_2026.csv
python 04_analysis.py                 ../data/nem_weather_halfhourly_2010_2026.csv   # needs 02
python 05_final_model_and_liveweek.py ../data/nem_weather_halfhourly_2010_2026.csv   # needs 03
cd ..
```

**P3: price direction** (about 10 minutes)
```
cd p3
python 01_eda_price.py                ../data/nem_weather_halfhourly_2010_2026.csv
python 02_stage1_models.py            ../data/nem_weather_halfhourly_2010_2026.csv
python 03_recent_window_check.py      ../data/nem_weather_halfhourly_2010_2026.csv
python 04_export_for_p5.py            ../data/nem_weather_halfhourly_2010_2026.csv
python 05_class_balance_analysis.py   ../data/nem_weather_halfhourly_2010_2026.csv   # needs 04
python 06_prediction_plots.py         ../data/nem_weather_halfhourly_2010_2026.csv   # needs 04
python 07_final_model_and_liveweek.py ../data/nem_weather_halfhourly_2010_2026.csv
python 08_report_figures.py                                                          # needs 02, 05, 07
cd ..
```

**P4: day types and input detector** (needs the frozen predictions written by P2 and P3)
```
cd p4
python p4_daytypes.py --data ../data/nem_weather_halfhourly_2010_2026.csv
# the comparison script expects data/ and both prediction files inside p4/
mkdir -p data && cp ../data/nem_weather_halfhourly_2010_2026.csv data/
cp ../p2/outputs/p2_frozen_predictions.parquet ../p3/outputs/p3_frozen_predictions.parquet .
python p4_compare_predictions.py
cd ..
```

**P5: confidence intervals, error detector and adaptation** (run from the repository root;
writes to `p5/results/full_run/`)
```
python p5/p5_drift_adaptation.py
```

**P1: final package**
```
python p1/train.py data/nem_weather_halfhourly_2010_2026.csv    # rebuilds p1/artifacts/ in under a minute
cd p1 && zip -r ../submission.zip model.py train.py features.py artifacts && cd ..
python path/to/project_kit/check_submission.py submission.zip
```

## 4. Where each result in the report comes from

Figure and table numbers refer to the submitted report.

| Report item | Script | Output file |
| --- | --- | --- |
| Fig. 1, typical normalised day profiles | `p4/p4_daytypes.py` | `p4/p4_outputs/figures/02_training_day_types.png` |
| Fig. 2, day-type shares, January-October | `p4/p4_daytypes.py` | `p4/p4_outputs/figures/04_matched_month_shares.png` |
| Fig. 3, demand monthly MAPE with 95% CIs | `p5/p5_drift_adaptation.py` | `p5/results/full_run/figures/demand_frozen_monthly_ci.png`, `p5/results/full_run/frozen_monthly_95ci.csv` |
| Fig. 4, demand error by time of day | `p2/04_analysis.py` | `p2/outputs/error_by_period_era.png`, `midday_summary.csv` |
| Fig. 5, worst demand week | `p2/04_analysis.py` | `p2/outputs/week_worst_2025.png` |
| Fig. 6, price monthly accuracy with 95% CIs | `p5/p5_drift_adaptation.py` | `p5/results/full_run/figures/price_frozen_monthly_ci.png`, `p5/results/full_run/frozen_monthly_95ci.csv` |
| Fig. 7, input drift score and alarms | `p4/p4_daytypes.py` | `p4/p4_outputs/figures/05_input_drift.png`, `tables/input_drift_alarms.csv` |
| Fig. 8, demand error alarms | `p5/p5_drift_adaptation.py` | `p5/results/full_run/figures/demand_error_drift_alerts.png` |
| Fig. 9, price error alarms | `p5/p5_drift_adaptation.py` | `p5/results/full_run/figures/price_error_drift_alerts.png` |
| Fig. 10 and Fig. 11, monthly results of the seven configurations | `p5/p5_drift_adaptation.py` | `p5/results/full_run/figures/{demand,price}_seven_strategies_monthly.png` |
| Fig. 12, class-1 share by hour and era | `p3/05_class_balance_analysis.py`, `p3/08_report_figures.py` | `p3/outputs/report/p3_class1_by_period.pdf` |
| Table 1, the 29 demand features | `p2/demand_features.py` | (feature definitions in the code) |
| Table 2, the 37 price-direction features | `p3/price_features.py` | (feature definitions in the code) |
| Table 3, demand model comparison | `p2/02_stage1_models.py` | `p2/outputs/stage1_validation.csv`, `stage1_grid.csv`, `p2_frozen_predictions.parquet` |
| Table 4, price-direction model comparison | `p3/02_stage1_models.py`, `p3/04_export_for_p5.py` | `p3/outputs/stage1_validation.csv`, `stage1_grid.csv`, `p3_frozen_predictions.parquet` |
| Table 5, retraining strategies | `p5/p5_drift_adaptation.py` | `p5/results/full_run/strategy_summary.csv`, `retrain_log.csv` |
| Table 6, live-week demand forecast | `p2/05_final_model_and_liveweek.py` | `p2/outputs/liveweek_forecast.csv`, `liveweek_weekly.csv` |
| Table 7, live-week price forecast | `p3/07_final_model_and_liveweek.py` | `p3/outputs/liveweek_forecast.csv`, `liveweek_weekly.csv` |
| Table 8 (Appendix A), annual results of frozen and adapted models | `p5/p5_drift_adaptation.py` | `p5/results/full_run/yearly_metrics.csv` |
| Algorithm 1 (Appendix A), chronological evaluation and adaptation | `p5/p5_drift_adaptation.py` | `p5/results/full_run/retrain_log.csv`, `drift_alert_log.csv` |
| Demand feature importance, ablation, VIC/QLD check (III-B, IV-B) | `p2/02_stage1_models.py`, `p2/04_analysis.py` | `p2/outputs/feature_importance.csv`, `ablation.csv`, `other_states.csv` |
| Demand degradation by year and month (IV-C) | `p2/04_analysis.py` | `p2/outputs/frozen_by_year_full.csv`, `frozen_monthly_mae.csv`, `months_lgbm_worse_than_yesterday.csv` |
| Demand training window (V-A) | `p2/03_recent_window_check.py` | `p2/outputs/window_choice.csv` |
| Price feature importance (IV-B) | `p3/02_stage1_models.py` | `p3/outputs/feature_importance.png` |
| Price degradation, class balance, LogReg logit shift (IV-C, VI-A) | `p3/05_class_balance_analysis.py` | `p3/outputs/frozen_by_year.csv`, `share_vs_gain_monthly.csv`, `class_weight_frozen.csv`, `post_spike_days.csv`, `logreg_logit_shift_2025_vs_2014.csv` |
| Price training window (V-B) | `p3/07_final_model_and_liveweek.py` | `p3/outputs/window_choice.csv` |
| Day-type errors, monthly correlations, alarm windows (II-B, IV-D) | `p4/p4_compare_predictions.py` | `p4/p4_comparison_outputs/tables/` |
| Detector thresholds, alarm and retraining dates (IV-D, IV-E, VI-B) | `p5/p5_drift_adaptation.py` | `p5/results/full_run/settings_used.json`, `drift_alert_log.csv`, `retrain_log.csv` |

## 5. Notes on reproducibility

* Leakage checks: `p2/check.py` and `price_features.check_no_leakage()` in `p3/` hide the
  market data of day D+1 and confirm that the features do not change.
* Price rank features and tied prices: the analysis in `p3/` ranks prices with NumPy's
  default sort, which may order tied prices differently on CPUs with different SIMD
  support. Price results computed on another machine can therefore differ by a few
  tenths of a percentage point (for example, the frozen price balanced accuracy is 75.84%
  in Table 4 and 75.89% in P5's run in Table 5). The final package ranks prices through a
  one-field structured key, whose tie order does not depend on the CPU, and rounds the two
  log-price features to 12 decimals in both training and prediction. Rebuilding with
  `p1/train.py` on a second machine gave artifacts identical to the committed ones.
  Details in `p3/README_P3.md`.
* The reported P3 numbers were produced on Linux x86-64 with the pinned library versions.
* `p3/package_demo/` is an early price-only package kept for reference; the submitted
  package is `p1/`.
