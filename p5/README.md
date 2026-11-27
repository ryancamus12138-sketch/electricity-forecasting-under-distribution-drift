# P5: Drift Detection and Model Adaptation

This module evaluates frozen and adapted LightGBM models for
NSW demand forecasting and price-direction classification.

## Running the experiments

Run from the project root:

```bash
python p5/p5_drift_adaptation.py
```

Use the project environment described in the root README and
`requirements.txt`.

Required input:

```text
data/nem_weather_halfhourly_2010_2026.csv
```

Paths are relative to the working directory.

## Experimental protocol

- Initial training: 2010–2013.
- Validation and detector threshold calibration: 2014.
- Frozen models: refitted on 2010–2014.
- Historical simulation: January 2015–October 2026.
- Predictions are made before observing each day's targets.
- Retraining uses data available through the current day and
  takes effect the following day.
- Each task and adaptation configuration allows at most six
  retraining occasions, excluding initial training.

The script contains the demand and price feature builders and
selected LightGBM configurations used in these experiments.

## Confidence intervals and drift detection

Monthly frozen-model MAPE and price accuracy are evaluated using:

- Normal intervals assuming independent half-hour observations.
- Hoeffding intervals for price accuracy.
- Day-block bootstrap intervals with 1,000 resamples.

The error detector compares mean loss over the latest 30 days
with the preceding 90 days. Daily loss is demand MAPE or price
misclassification rate.

Each task's threshold is the larger of zero and the 90th
percentile of scores calculated from 2014 validation errors.
Three consecutive threshold exceedances trigger an alarm.

After an alarm, the consecutive-day counter resets. Repeated
alarms can therefore occur within one sustained exceedance
period. After retraining, the detector history is cleared.

## Adaptation configurations

Seven configurations are evaluated separately for each task:

- Frozen: no retraining.
- Periodic × All / Mid / Recent.
- Drift-triggered × All / Mid / Recent.

Periodic retraining occurs every two years, starting at the
end of 2016.

Training windows:

- All: expanding window beginning in 2010.
- Mid: expanding window beginning in 2015.
- Recent: latest 1,095 days.

## Configuration

Settings are defined near the bottom of
`p5_drift_adaptation.py`.

- `QUICK_TEST`: use a shortened simulation for development.
- `MAX_RETRAINS`: retraining budget, set to 6.
- `N_BOOTSTRAP`: bootstrap repetitions, set to 1,000.
- `SAVE_PREDICTIONS`: save half-hour predictions; disabled by default.
- `MAKE_PLOTS`: generate report figures.

## Outputs

Full-run outputs are written to:

```text
p5/results/full_run/
```

| File | Contents |
|---|---|
| `model_selection_2014.csv` | Selected model parameters and validation scores |
| `validation_2014_daily.csv` | Daily validation metrics |
| `daily_metrics.csv.gz` | Daily metrics and detector signals for all configurations |
| `monthly_metrics.csv` | Monthly performance |
| `yearly_metrics.csv` | Annual performance |
| `strategy_summary.csv` | Overall performance and retraining counts |
| `frozen_monthly_95ci.csv` | Monthly frozen-model confidence intervals |
| `drift_alert_log.csv` | Alarm dates, scores, thresholds and action status |
| `retrain_log.csv` | Retraining dates, training windows and effective dates |
| `settings_used.json` | Recorded experiment settings and feature names |
| `figures/` | Generated report figures |

Quick-test outputs are written to `p5/results/quick_test/`.

When enabled, half-hour predictions are saved under
`predictions/`, using Parquet when `pyarrow` is available
and compressed CSV otherwise.

## Main findings

- Periodic/All achieved the lowest demand MAPE: 2.912%.
- Periodic/Recent achieved the highest price balanced
  accuracy: 79.175%, close to Periodic/All at 79.166%.
- Periodic configurations used five retraining occasions;
  drift-triggered configurations used six.
- Drift-triggered budgets were exhausted by January 2020
  for demand and during 2018 for price.
- Under these settings, periodic retraining outperformed
  drift-triggered retraining on aggregate metrics.

## Scope

This script produces historical simulation results for the
report. It does not build the final live-evaluation model
package; that is handled by the P1 submission pipeline.