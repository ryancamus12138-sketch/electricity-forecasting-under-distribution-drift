# P4: Day types and online input drift

This package contains the completed independent numerical analysis, generated
outputs, and an optional comparison path for teammates' frozen predictions.
It does not contain a written submission report or demand/price forecasting models.

## Run in the project kit

1. Copy `p4_daytypes.py` and `p4_input_detector.py` into the kit root, alongside
   `data/`, `harness/`, and the original `requirements.txt`.
2. Use the project's Python 3.11 virtual environment and installed requirements.
3. Run:

```powershell
python p4_daytypes.py
```

All output is saved to `p4_outputs/`; no plot windows need to be closed.
The package already includes the outputs generated from the released CSV.
The original CSV is not bundled. The existing `features.py` is not modified.

For another data or output location:

```powershell
python p4_daytypes.py --data "C:/path/to/nem_weather_halfhourly_2010_2026.csv" --output "C:/path/to/p4_outputs"
```

## Numerical checkpoints

| Item | Expected result for the released dataset |
|---|---|
| Daily profiles | 6148 rows x 48 intervals |
| PCA/clustering fit period | 2010-2013 only |
| PCA components | 5 |
| Retained training variance | 96.2424% |
| Selected k | 2, highest training silhouette among k=2,...,8 |
| Training cluster counts | Cluster 0: 794; cluster 1: 667 |
| Calibration period | 2014 only |
| Threshold | 0.37162123889720555 |
| Alarms during 2015-2026 October | 62 |
| First signal | End of 2015-01-05; earliest forecast affected: 2015-01-06 |

Cluster 0 is named `Evening-peak`; cluster 1 is named `Daytime-plateau`.
Names describe the fitted training profiles, not guaranteed properties of all
later days assigned to those clusters. Labels are arbitrary, not ordinal.

## Figures

Each figure is supplied as PNG and SVG in `p4_outputs/figures/`.

| File prefix | Content |
|---|---|
| 01 | First observed day's raw demand profile; an illustration, not a representative-day claim |
| 02 | Mean normalized training profiles for the two clusters |
| 03 | Day-type shares by observed calendar year; 2026 is January-October |
| 04 | Matched-month comparison: January-October in every year |
| 05 | Trailing distance statistic, fixed threshold and new alarm dates |
| 06 | Individual and cumulative PCA explained training variance |
| 07 | Silhouette and inertia comparison for k=2,...,8 |
| 08 | Training-period monthly and weekday/weekend cluster composition |
| 09 | Raw and normalized mean profiles across eras using matched months |

Use an appropriate small selection in the main report, subject to the group's
10-page limit. The group must write its own captions, interpretation and report
text in accordance with the project rules; these files are evidence and tooling.

## Tables and fitted objects

`p4_outputs/tables/` contains daily labels/distances (CSV and Parquet), all alarm
dates and effective dates, annual/monthly drift summaries, cluster selection,
PCA variance/components, calendar interpretation, matched-month shares, and
market-event context with primary-source URLs.

`p4_outputs/artifacts/` contains `daytype_models.joblib` and
`detector_config.json`. Their PCA and clustering stay fixed after fitting on
2010-2013. The JSON includes library versions, the dataset SHA-256, threshold,
timing, and the six historical distances needed to start a 2015 replay.
Do not load untrusted external joblib files.

## Online detector rule

1. Observe all 48 intervals of market day D after that day ends.
2. Divide the demand values by that day's mean and apply the frozen PCA.
3. Calculate Euclidean distance to the nearest frozen cluster center.
4. Average that distance over D and the preceding six market days.
5. Compare against the 99th percentile of the same statistic during 2014.
6. Signal once on the third consecutive day strictly above the threshold.
7. Reset the consecutive counter on a day at or below the threshold.
8. The signal may affect the D+1 forecast at the earliest.

The detector starts its consecutive counter at zero on 2015-01-01. Its distance
window is seeded using 2014-12-26 to 2014-12-31. An uninterrupted high-score
episode is not repeatedly signaled at year boundaries. This explains why all
days can exceed the threshold in a year with zero new alarms.

## Optional comparison after teammates supply predictions

Request predictions from the **frozen** models, covering 2015-01-01 through
2026-10-31. Accept CSV or Parquet with:

```text
timestamp, model, y_true, y_pred, c_true, c_pred
```

`timestamp` must be the interval-end timestamp in timezone-naive market time,
including next-day 00:00 as the previous market day's final interval. Rows must
be unique by `(timestamp, model)`. Supply a target pair or both pairs; unused
targets may be missing. Price labels must follow the spec's previous-day mean
price definition. Keep frozen and adapted results clearly separated.

```powershell
python p4_daytypes.py --predictions frozen_predictions.parquet
```

To select one known frozen model from a mixed file:

```powershell
python p4_daytypes.py --predictions predictions.parquet --model frozen_ridge
```

This adds monthly MAPE/accuracy alongside input statistics and day-type shares,
errors grouped by day type, joined half-hour predictions, and a comparison plot
per model. Check interval/day coverage before comparing months. Confidence
intervals, the error detector and adaptation experiments remain P5's work.
No teammate-error results are fabricated when a prediction file is absent.

## Interpretation and report checklist

- Explain why daily-mean normalization was chosen for shape analysis and what
  absolute demand-level information it removes; use raw profiles as context.
- Explain 95% as a training-variance criterion, not forecast accuracy. The five
  components preserve 96.24% of training variance, not necessarily future variance.
- Justify k using training scores and interpretable profiles. Lower inertia
  alone does not justify more clusters. Selection criteria were not tuned on
  post-2014 prediction errors.
- Describe the strong seasonality in the training clusters. `Mon-Fri` includes
  public holidays and must not be called a holiday-adjusted working-day category.
- Explain annual and matched-month changes. Matched months address coverage,
  but do not control for weather or every other confounder.
- A later day is always assigned to its nearest cluster, even when far from both
  centers. A common label does not imply an unchanged shape.
- This detector monitors normalized demand history in five retained PCs. It may
  miss demand-level shifts, changes in discarded PCs, and changes in other inputs.
- The empirical 99th percentile is a reference cutoff, not a 99% probability of
  drift or a guaranteed 1% sequential false-alarm rate. Daily scores overlap and
  are dependent; a single calibration year may not cover all normal variability.
- Neither input drift nor error drift alone proves a change in P(Y|X). Compare
  with frozen errors before claiming harmful drift. A relation can also change
  without a large change in average error.
- Market events are contextual evidence. The plus/minus-30-day comparison is
  exploratory; coincidence and absence of a fresh alarm do not establish causality.
- Daily profiles, their daily mean, labels and alarms are known only after the
  observed day ends. They must not leak the forecast day's realized demand into
  day-ahead model features.
- The main report must contain assessable evidence; appendices alone are not
  sufficient. The group writes Introduction, Data Analysis and Conclusion itself.

## Outstanding collaboration

P2/P3/P5: provide frozen predictions to complete the actual error comparison.
P5: use the supplied streaming detector if desired, implementing its own
retraining policy and at most six deployed-model replacements per task/model/
strategy. Sixty-two candidate signals do not authorize sixty-two retrainings.
P1: integrate figures/code and agree report space. Whole-group conclusions need
the final forecasting and adaptation results.
