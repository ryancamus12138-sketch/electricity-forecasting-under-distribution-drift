# P4 handoff

## To P1

- Code: `p4_daytypes.py`; streaming interface: `p4_input_detector.py`.
- Figures: `p4_outputs/figures/`, PNG and editable vector SVG.
- Result tables: `p4_outputs/tables/`.
- Fitted PCA and k-means: `p4_outputs/artifacts/daytype_models.joblib`.
- Provenance/settings: `detector_config.json` and `run_summary.json`.
- No change to shared `features.py`. These are diagnostic analysis artifacts,
  not the final forecasting submission package.

## To P5

Use `input_drift_alarms.csv` for precomputed candidate signals. `signal_day` is
the observed market day D, and `effective_from` is the earliest forecast day D+1.
The signal becomes available at (D+1) 00:00 AEST, after D's final interval.
Daily flags before 2015 are left missing, not marked as no-drift observations.

For a genuine chronological replay, call the separate streaming interface:

```python
from p4_input_detector import InputDriftDetector

detector = InputDriftDetector("p4_outputs/artifacts")

# profiles must contain raw 48-point profiles, in consecutive date order,
# beginning on 2015-01-01. No future observations are passed to observe().
for day, profile in profiles.iterrows():
    signal = detector.observe(day, profile.to_numpy())
    if signal["drift_alarm"]:
        # Your policy may retrain at the end of day D, using data through D.
        # Any new deployed model first affects the forecast for D+1.
        # Enforce the separate six-retrain budget here.
        pass
```

Reinstantiate the detector at the start of every strategy replay. It has a
frozen historical reference; it does not reset centers or change the threshold
after a model retraining. Its input statistic is shared history, not model error.
The two kinds of detectors should be reported separately.

For joins, `daily_daytypes_and_drift.parquet` contains `day`, `cluster`,
`day_type`, `distance`, `distance_7d`, daily flags and `available_at`.
`available_at` is the next midnight, when the observed market day has finished.

## From P2/P3/P5

Supply frozen predictions with unique `(timestamp, model)` records and target
pairs as specified in `P4_README.md`. Clearly identify model variants and
training cutoff. Partial coverage must be documented. P4's comparison option
will join by the correctly shifted market day; it uses actual day type only
for retrospective error analysis, never as a forecast-day feature.

## Primary sources for historical context

Sources were checked on 2026-11-07. They supply contextual event descriptions,
not additional training/tuning/feature data. The runtime uses no network calls.
The generated `market_event_context.csv` reports every included event, its
source, event-period statistic, and alarms in a declared descriptive window.

- Five-Minute Settlement, 2021-10-01:
  https://www.aemo.com.au/initiatives/major-programs/past-major-programs/five-minute-settlement/5ms-program-management/5ms-commencement
- AEMO Q4 2021 context on distributed PV, weather and operational demand:
  https://www.aemo.com.au/newsroom/media-release/q4-qed_renewables-drive-new-records-in-volatile-december-quarter
- NEM market suspension, 2022-06-15:
  https://aemo.com.au/newsroom/media-release/aemo-suspends-nem-wholesale-market
- Liddell retirement, 2023-04-28:
  https://www.agl.com.au/about-agl/news-centre/2023/april/agls-liddell-power-station-closes-after-52-years-of-operation
- AEMO Q4 2024 context, published 2025-01-30:
  https://www.aemo.com.au/newsroom/media-release/national-electricity-market-hits-new-demand-and-renewable-energy-records-in-december-quarter

Quarterly developments are represented as periods, not invented single-day
onsets. Supply/settlement events need not cause changes in a demand-only
detector. Do not claim that all alarms correspond to these events, or that
the detector identifies causal effects or concept drift.
