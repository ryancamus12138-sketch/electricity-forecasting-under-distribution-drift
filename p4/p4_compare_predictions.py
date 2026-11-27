"""Join P2/P3 frozen predictions to P4's fixed day types and input alarms.

Run beside p4_daytypes.py after generating p4_outputs:
    python p4_compare_predictions.py

This is retrospective analysis. No forecaster, PCA, cluster or detector is
trained, tuned or updated. Same-day day types must not become forecast inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

START = pd.Timestamp("2015-01-01")
END = pd.Timestamp("2026-10-31")
VALID_START = pd.Timestamp("2014-01-01")
N_PERIODS = 48
BASELINE = "baseline_yesterday"
DAY_NAMES = {0: "Evening-peak", 1: "Daytime-plateau"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def market_day(index):
    return (pd.DatetimeIndex(index) - pd.Timedelta(minutes=30)).normalize()


def load_reference(project):
    data_path = project / "data/nem_weather_halfhourly_2010_2026.csv"
    source = pd.read_csv(data_path, parse_dates=["timestamp"]).set_index("timestamp")
    require(not source.index.hasnans and not source.index.has_duplicates,
            "Released CSV contains missing or duplicate timestamps")
    require(source.index.tz is None and source.index.is_monotonic_increasing,
            "Released CSV must be ordered in timezone-naive AEST")
    require(source.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all(),
            "Released CSV is not a continuous half-hour grid")
    day = market_day(source.index)
    require(pd.Series(day).value_counts().eq(N_PERIODS).all(), "Incomplete market days")
    require(source[["nsw_demand", "nsw_price"]].notna().all().all(), "Missing targets")

    # Match harness/dayahead.py: Series.mean() over each day's 48 values.
    # GroupBy.mean() uses a different floating-point reduction; on one exact
    # price tie it changes a label. Strict > must use the harness convention.
    daily_price_mean = source.nsw_price.groupby(day).agg(lambda values: values.mean())
    previous_mean = pd.Series(day, index=source.index).map(daily_price_mean.shift(1))
    reference = pd.DataFrame({
        "day": day,
        "y_true": source.nsw_demand,
        "c_true": (source.nsw_price > previous_mean).astype(int),
    }, index=source.index)
    for model, lag in [(BASELINE, 48), ("baseline_lastweek", 336)]:
        reference[f"demand_{model}"] = source.nsw_demand.shift(lag)
        reference[f"price_{model}"] = (source.nsw_price.shift(lag) > previous_mean).astype(int)

    p4_dir = project / "p4_outputs"
    config_path = p4_dir / "artifacts/detector_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_digest = sha256(data_path)
    require(data_digest == config["dataset_sha256"], "P4 artifacts use a different dataset")
    daily = pd.read_parquet(p4_dir / "tables/daily_daytypes_and_drift.parquet")
    daily.index = pd.DatetimeIndex(daily.index)
    require(not daily.index.has_duplicates, "Duplicate P4 daily rows")
    require(daily.index.equals(pd.DatetimeIndex(day.unique(), name=daily.index.name)),
            "P4 daily results do not match released market dates")
    require(daily.cluster.isin(DAY_NAMES).all(), "Unexpected day-type labels")
    require(np.allclose(daily.daily_mean_MW.to_numpy(),
                        source.nsw_demand.groupby(day).mean().to_numpy(), atol=1e-8, rtol=0),
            "P4 saved daily means do not match the released data")
    require(pd.DatetimeIndex(daily.available_at).equals(daily.index + pd.Timedelta(days=1)),
            "P4 day-type availability is not at the next market midnight")
    require(daily.loc[START:END, ["distance", "distance_7d", "drift_alarm"]].notna().all().all(),
            "P4 simulation statistics are incomplete")
    return reference, daily, config, data_digest


def validate_predictions(frame, task, reference):
    """Fail closed on malformed times, incomplete days, or inconsistent truth.

    Names are scoped by task: demand/lgbm and price/lgbm are different models.
    Unused all-null target columns are ignored; active target pairs must be full.
    """
    frame = frame.copy()
    pair = ("y_true", "y_pred") if task == "demand" else ("c_true", "c_pred")
    required = {"timestamp", "model", *pair}
    require(required.issubset(frame.columns), f"{task}: missing {required - set(frame.columns)}")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="raise")
    times = pd.DatetimeIndex(frame.timestamp)
    require(times.tz is None and not times.hasnans, f"{task}: use nonmissing naive AEST timestamps")
    require(frame.model.notna().all() and frame.model.astype(str).str.strip().ne("").all(),
            f"{task}: model names must be nonempty")
    frame["model"] = frame.model.astype(str)
    require(not frame.duplicated(["timestamp", "model"]).any(),
            f"{task}: duplicate timestamp/model rows")
    require(times.isin(reference.index).all(), f"{task}: timestamp not in released CSV half-hour grid")
    frame["day"] = market_day(times)
    require(frame.day.between(VALID_START, END).all(), f"{task}: unexpected period outside 2014--2026-10")
    frame["task"] = task
    frame["period"] = np.where(frame.day < START, "validation", "simulation")
    if "split" in frame.columns:
        expected = np.where(frame.day < START, "valid", "simulation")
        require(np.array_equal(frame.split.to_numpy(), expected), f"{task}: split/date disagreement")
    for column in pair:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        require(np.isfinite(frame[column].to_numpy(dtype=float)).all(), f"{task}: {column} is missing/nonfinite")
    truth = reference[pair[0]].reindex(times).to_numpy()
    if task == "demand":
        require(frame.y_true.gt(0).all(), "Demand truth must be positive")
        require(frame.y_pred.between(0, 20000).all(), "Demand predictions must be in [0, 20000] MW")
        require(np.allclose(frame.y_true.to_numpy(), truth, atol=1e-6, rtol=0),
                "Demand truth differs from released CSV")
        frame["absolute_error_MW"] = (frame.y_true - frame.y_pred).abs()
        frame["error_percent"] = 100 * frame.absolute_error_MW / frame.y_true
    else:
        require(frame.c_true.isin([0, 1]).all() and frame.c_pred.isin([0, 1]).all(),
                "Price classes must be 0 or 1")
        require(np.array_equal(frame.c_true.to_numpy(), truth),
                "Price truth differs from authoritative previous-day-mean labels")
        frame["correct_percent"] = frame.c_true.eq(frame.c_pred).astype(float) * 100
        frame["error_percent"] = 100 - frame.correct_percent

    checks = []
    expected_index = reference.index[reference.day.between(VALID_START, END)]
    for model, group in frame.groupby("model", sort=True):
        actual = pd.DatetimeIndex(group.timestamp.sort_values())
        require(actual.equals(expected_index), f"{task}/{model}: incomplete 2014/simulation coverage")
        counts = group.groupby("day").size()
        require(counts.eq(48).all(), f"{task}/{model}: a market day does not have 48 intervals")
        baseline_checked = model in [BASELINE, "baseline_lastweek"]
        if baseline_checked:
            expected_pred = reference[f"{task}_{model}"].reindex(pd.DatetimeIndex(group.timestamp)).to_numpy()
            if task == "demand":
                matched = np.allclose(group.y_pred.to_numpy(), expected_pred, atol=1e-6, rtol=0)
            else:
                matched = np.array_equal(group.c_pred.to_numpy(), expected_pred)
            require(matched, f"{task}/{model}: predictions do not match official baseline")
        checks.append({"task": task, "model": model, "rows": len(group),
                       "validation_intervals": int(group.period.eq("validation").sum()),
                       "simulation_intervals": int(group.period.eq("simulation").sum()),
                       "simulation_days": int(group.loc[group.period.eq("simulation"), "day"].nunique()),
                       "truth_matches_released_data": True,
                       "complete_48_point_days": True, "baseline_checked": baseline_checked})
    require(BASELINE in frame.model.unique(), f"{task}: yesterday baseline is needed for comparison")
    baseline = frame.loc[frame.model.eq(BASELINE), ["timestamp", "error_percent"]]
    baseline = baseline.rename(columns={"error_percent": "baseline_error_percent"})
    frame = frame.merge(baseline, on="timestamp", how="left", validate="many_to_one")
    frame["excess_error_pp"] = frame.error_percent - frame.baseline_error_percent
    keep = ["timestamp", "task", "model", "day", "period", *pair,
            "error_percent", "baseline_error_percent", "excess_error_pp"]
    keep += ["absolute_error_MW"] if task == "demand" else ["correct_percent"]
    return frame[keep], checks


def score_groups(frame, keys):
    """Metrics are pooled over intervals, never averaged class-wise over days."""
    rows = []
    for key, group in frame.groupby(keys, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row.update(intervals=len(group), observed_days=group.day.nunique(),
                   error_percent=group.error_percent.mean(),
                   baseline_error_percent=group.baseline_error_percent.mean(),
                   excess_error_pp=group.excess_error_pp.mean())
        if group.task.iloc[0] == "demand":
            row.update(demand_MAPE_percent=group.error_percent.mean(),
                       demand_MAE_MW=group.absolute_error_MW.mean())
        else:
            recalls = [float(group.loc[group.c_true.eq(c), "c_pred"].eq(c).mean() * 100)
                       if group.c_true.eq(c).any() else np.nan for c in [0, 1]]
            row.update(price_accuracy_percent=group.correct_percent.mean(),
                       price_balanced_accuracy_percent=float(np.nanmean(recalls)),
                       price_class1_share_percent=group.c_true.mean() * 100,
                       recall0_percent=recalls[0], recall1_percent=recalls[1])
        rows.append(row)
    return pd.DataFrame(rows)


def monthly_context(daily):
    simulated = daily.loc[START:END].copy()
    simulated["month_start"] = simulated.index.to_period("M").to_timestamp()
    simulated["evening_peak"] = simulated.cluster.eq(0).astype(float) * 100
    return simulated.groupby("month_start").agg(
        days=("cluster", "size"), mean_distance=("distance", "mean"),
        mean_distance_7d=("distance_7d", "mean"),
        evening_peak_share_percent=("evening_peak", "mean"),
        above_threshold_percent=("above_threshold", lambda values: values.astype(float).mean() * 100),
        alarms=("drift_alarm", lambda values: int(values.sum())),
    ).reset_index()


def correlations(monthly):
    rows = []
    for (task, model), group in monthly.groupby(["task", "model"], sort=True):
        month_number = group.month_start.dt.month
        for predictor in ["mean_distance_7d", "evening_peak_share_percent"]:
            for outcome in ["error_percent", "excess_error_pp"]:
                for adjustment in ["none", "demean_within_calendar_month"]:
                    x, y = group[predictor].copy(), group[outcome].copy()
                    if adjustment != "none":
                        x = x - x.groupby(month_number).transform("mean")
                        y = y - y.groupby(month_number).transform("mean")
                    variable = x.std() > 1e-12 and y.std() > 1e-12
                    rows.append({"task": task, "model": model, "predictor": predictor,
                                 "outcome": outcome, "adjustment": adjustment, "months": len(group),
                                 "pearson_r": x.corr(y) if variable else np.nan,
                                 "spearman_r": x.corr(y, method="spearman") if variable else np.nan})
    return pd.DataFrame(rows)


def alarm_comparisons(simulated, daily, window):
    dates = pd.DatetimeIndex(daily.loc[START:END].index[
        daily.loc[START:END, "drift_alarm"].astype(bool)])
    rows = []
    for (task, model), group in simulated.groupby(["task", "model"], sort=True):
        by_day = group.groupby("day")[["error_percent", "excess_error_pp"]].mean()
        for signal in dates:
            before_days = pd.date_range(signal - pd.Timedelta(days=window), periods=window)
            after_days = pd.date_range(signal + pd.Timedelta(days=1), periods=window)
            before = by_day.reindex(before_days).dropna()
            after = by_day.reindex(after_days).dropna()
            row = {"task": task, "model": model, "signal_day": signal,
                   "effective_from": signal + pd.Timedelta(days=1),
                   "window_days": window, "before_days": len(before), "after_days": len(after),
                   "complete_window": len(before) == window and len(after) == window,
                   "overlaps_other_alarm_window": any(
                       0 < abs((other - signal).days) <= 2 * window for other in dates)}
            row.update(before_error_percent=before.error_percent.mean(),
                       after_error_percent=after.error_percent.mean(),
                       after_minus_before_error_pp=after.error_percent.mean() - before.error_percent.mean(),
                       before_excess_error_pp=before.excess_error_pp.mean(),
                       after_excess_error_pp=after.excess_error_pp.mean(),
                       after_minus_before_excess_error_pp=after.excess_error_pp.mean() - before.excess_error_pp.mean())
            rows.append(row)
    details = pd.DataFrame(rows)
    complete = details.loc[details.complete_window]
    summaries = []
    for (task, model), group in complete.groupby(["task", "model"], sort=True):
        summaries.append({"task": task, "model": model, "complete_alarm_windows": len(group),
                          "overlapping_windows": int(group.overlaps_other_alarm_window.sum()),
                          "windows_with_higher_after_error": int(group.after_minus_before_error_pp.gt(1e-10).sum()),
                          "windows_with_lower_after_error": int(group.after_minus_before_error_pp.lt(-1e-10).sum()),
                          "mean_after_minus_before_error_pp": group.after_minus_before_error_pp.mean(),
                          "median_after_minus_before_error_pp": group.after_minus_before_error_pp.median(),
                          "mean_change_in_excess_error_pp": group.after_minus_before_excess_error_pp.mean()})
    return details, pd.DataFrame(summaries)


def save_figure(fig, output, name):
    fig.tight_layout()
    for extension in ["png", "svg"]:
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_results(monthly, by_type, windows, output):
    colors = {BASELINE: "#7a7a7a", "baseline_lastweek": "#b39a53",
              "ridge": "#1678b5", "logreg": "#1678b5", "lgbm": "#ca4d32"}
    for task, figure_name in [("demand", "10_demand_monthly_and_input_drift"),
                              ("price", "11_price_monthly_and_input_drift")]:
        part = monthly.loc[monthly.task.eq(task)]
        metric = "demand_MAPE_percent" if task == "demand" else "price_accuracy_percent"
        ylabel = "Demand MAPE (%)" if task == "demand" else "Price accuracy (%)"
        fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [1.2, 1]})
        for model, group in part.groupby("model", sort=True):
            axes[0].plot(group.month_start, group[metric], label=model,
                         color=colors.get(model), linewidth=1.2)
        axes[0].set(ylabel=ylabel, title=f"Frozen {task} models: January 2015--October 2026")
        axes[0].legend(ncol=2, fontsize=8)
        context = part.drop_duplicates("month_start").sort_values("month_start")
        line1 = axes[1].plot(context.month_start, context.mean_distance_7d,
                             color="#1678b5", label="Mean input score")
        right = axes[1].twinx()
        line2 = right.plot(context.month_start, context.evening_peak_share_percent,
                           color="#c68b13", label="Evening-peak share")
        axes[1].set(ylabel="Monthly mean 7-day distance", xlabel="Market month (AEST)")
        right.set(ylabel="Evening-peak days (%)", ylim=(0, 105))
        axes[1].legend(line1 + line2, [line.get_label() for line in line1 + line2], fontsize=8)
        for axis in axes:
            axis.grid(alpha=.22)
        save_figure(fig, output, figure_name)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, task, metric, label in [
        (axes[0], "demand", "demand_MAPE_percent", "Demand MAPE (%)"),
        (axes[1], "price", "price_accuracy_percent", "Price accuracy (%)"),
    ]:
        part = by_type.loc[by_type.task.eq(task)]
        models = sorted(part.model.unique())
        positions = np.arange(len(models))
        for cluster, color, shift in [(0, "#287cae", -.18), (1, "#e29335", .18)]:
            values = part.loc[part.cluster.eq(cluster)].set_index("model")[metric].reindex(models)
            axis.bar(positions + shift, values, width=.35, color=color, label=DAY_NAMES[cluster])
        axis.set_xticks(positions, models, rotation=25, ha="right", fontsize=8)
        axis.set(ylabel=label, title=f"Frozen {task}: observed day types")
        axis.grid(axis="y", alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle("Pooled 2015--2026-10 comparisons; season and year composition differ", fontsize=10)
    save_figure(fig, output, "12_frozen_errors_by_daytype")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    rng = np.random.default_rng(42)
    for axis, task in zip(axes, ["demand", "price"]):
        part = windows.loc[windows.task.eq(task) & windows.complete_window]
        models = sorted(part.model.unique())
        for pos, model in enumerate(models):
            values = part.loc[part.model.eq(model), "after_minus_before_error_pp"].to_numpy()
            axis.scatter(pos + rng.uniform(-.1, .1, len(values)), values,
                         s=12, alpha=.45, color=colors.get(model))
            axis.plot([pos - .18, pos + .18], [np.median(values)] * 2, color="black", lw=2)
        axis.axhline(0, color="gray", linestyle="--", linewidth=1)
        axis.set_xticks(range(len(models)), models, rotation=25, ha="right", fontsize=8)
        axis.set(title=f"Frozen {task}", ylabel="After minus before error (pp)")
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Input-alarm windows: descriptive comparison; black bars are medians", fontsize=10)
    save_figure(fig, output, "13_error_changes_around_input_alarms")


def run(project, output, window=7):
    project, output = Path(project).resolve(), Path(output).resolve()
    require(window >= 1, "Alarm window must be positive")
    reference, daily, config, data_digest = load_reference(project)
    frames, validation, provenance = [], [], []
    for task, filename in [("demand", "p2_frozen_predictions.parquet"),
                            ("price", "p3_frozen_predictions.parquet")]:
        path = project / filename
        frame, checks = validate_predictions(pd.read_parquet(path), task, reference)
        frames.append(frame)
        validation.extend(checks)
        provenance.append({"file": filename, "sha256": sha256(path), "rows": len(frame),
                           "training_provenance": "Provided as frozen; fit cutoff is not embedded in the supplied files."})
    predictions = pd.concat(frames, ignore_index=True)
    simulation = predictions.loc[predictions.period.eq("simulation")].copy()
    labels = daily[["cluster", "day_type", "distance", "distance_7d", "above_threshold",
                    "drift_alarm", "available_at"]].rename_axis("day").reset_index()
    simulation = simulation.merge(labels, on="day", how="left", validate="many_to_one")
    require(simulation.cluster.notna().all(), "Unmatched P4 dates")
    simulation["month_start"] = simulation.day.dt.to_period("M").dt.to_timestamp()
    simulation["year"] = simulation.day.dt.year

    overall = score_groups(predictions, ["task", "model", "period"])
    monthly = score_groups(simulation, ["task", "model", "month_start"])
    monthly = monthly.merge(monthly_context(daily), on="month_start", validate="many_to_one")
    require(monthly.observed_days.eq(monthly.days).all(), "Monthly coverage mismatch")
    require(monthly.intervals.eq(monthly.days * 48).all(), "Incomplete month intervals")
    by_type = score_groups(simulation, ["task", "model", "cluster", "day_type"])
    yearly = score_groups(simulation, ["task", "model", "year"])
    yearly_type = score_groups(simulation, ["task", "model", "year", "cluster", "day_type"])
    assoc = correlations(monthly)
    alarm_details, alarm_summary = alarm_comparisons(simulation, daily, window)

    # Only write outputs after both files pass all validation.
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    exports = {
        "prediction_validation": pd.DataFrame(validation), "validation_and_frozen_metrics": overall,
        "frozen_monthly_errors_and_input_drift": monthly, "frozen_yearly_metrics": yearly,
        "frozen_errors_by_daytype": by_type, "frozen_yearly_errors_by_daytype": yearly_type,
        "monthly_descriptive_associations": assoc, "input_alarm_error_windows": alarm_details,
        "input_alarm_error_summary": alarm_summary,
    }
    for name, frame in exports.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    simulation.to_parquet(tables / "frozen_predictions_with_daytypes.parquet", index=False)
    plot_results(monthly, by_type, alarm_details, figures)
    summary = {
        "status": "P2/P3 comparison complete; both files passed strict validation",
        "simulation_period": [str(START.date()), str(END.date())],
        "models_by_task": {task: sorted(frame.model.unique().tolist())
                           for task, frame in simulation.groupby("task", sort=True)},
        "simulation_days_per_model": 4322, "simulation_intervals_per_model": 207456,
        "months_per_model": 142, "input_alarms": int(daily.loc[START:END, "drift_alarm"].sum()),
        "alarm_comparison_window_days": window,
        "dataset_sha256": data_digest, "prediction_sources": provenance,
        "p4_reference_config_sha256": sha256(project / "p4_outputs/artifacts/detector_config.json"),
        "p4_daily_results_sha256": sha256(project / "p4_outputs/tables/daily_daytypes_and_drift.parquet"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "limits": [
            "No forecasting model, PCA, clustering or detector was fitted or updated.",
            "2014 validation is reported separately and excluded from simulation comparisons.",
            "Model names are scoped by task; unused all-null target columns are ignored.",
            "Correlation and alarm-window comparisons are descriptive, not causal or independent tests.",
            "Calendar-month demeaning removes recurring monthly means, not trends or weather confounding.",
            "Alarm windows may overlap; incomplete windows are excluded from the alarm summary.",
            "Error is MAPE for demand and 100 minus accuracy for price; positive changes mean worse errors.",
            "Input signals do not authorize more than six deployed replacements per task/model/strategy.",
            "Training cutoffs and frozen training behaviour still require teammates' provenance confirmation.",
            "Confidence intervals, error-based detection and adaptation remain P5's work.",
        ],
    }
    (output / "comparison_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["status"])
    print(overall.loc[overall.period.eq("simulation")].to_string(index=False))
    print("\nDay-type results:\n" + by_type.to_string(index=False))
    print("\nAlarm-window summary:\n" + alarm_summary.to_string(index=False))
    print("\nSaved to: " + str(output))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent,
                        help="Project kit containing data, p4_outputs, and both prediction files")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--alarm-window-days", type=int, default=7)
    args = parser.parse_args()
    run(args.project, args.output or args.project / "p4_comparison_outputs", args.alarm_window_days)


if __name__ == "__main__":
    main()
