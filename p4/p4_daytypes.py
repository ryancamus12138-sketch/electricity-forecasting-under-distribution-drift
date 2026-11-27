# @Version  :   1.0
# @Author   :   Humphrey Bai
# @File     :   p4_daytypes.py
# @Time     :   2026/11/7 18:20

from pathlib import Path
import pandas as pd

# ===== Command-line configuration and non-interactive figure export =====
import argparse
import matplotlib
matplotlib.use("Agg")

parser = argparse.ArgumentParser(description="P4 day-type analysis and online input drift monitoring")
parser.add_argument("--data", type=Path, default=None, help="Released half-hourly CSV")
parser.add_argument("--output", type=Path, default=None, help="Output directory")
parser.add_argument("--predictions", type=Path, default=None, help="Optional frozen predictions, CSV or Parquet")
parser.add_argument("--model", default=None, help="Optional model name to select from the prediction file")
args = parser.parse_args()
OUTPUT_DIR = (args.output or Path(__file__).resolve().parent / "p4_outputs").resolve()
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
_figure_names = iter([
    "01_example_day", "02_training_day_types", "03_annual_day_type_shares",
    "04_matched_month_shares", "05_input_drift"
])


def save_figure(name):
    """Save publication-ready raster and vector copies, then close the figure."""
    current = plt.gcf()
    current.tight_layout()
    current.savefig(FIGURES_DIR / f"{name}.png", dpi=180, bbox_inches="tight")
    current.savefig(FIGURES_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(current)


# Project directory containing this script
PROJECT_DIR = Path(__file__).resolve().parent

# Path to the original dataset
DATA_PATH = (args.data or PROJECT_DIR / "data" / "nem_weather_halfhourly_2010_2026.csv").resolve()

# Load the CSV and parse timestamp as datetime
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

print("===== Dataset overview =====")
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))
print("Start timestamp:", df["timestamp"].min())
print("End timestamp:", df["timestamp"].max())

print("\n===== First five rows of NSW demand =====")
print(df[["timestamp", "nsw_demand"]].head())

print("\n===== Data quality checks =====")
print("Total missing values:", df.isna().sum().sum())
print("Duplicate timestamps:", df["timestamp"].duplicated().sum())

# ===== Reshape half-hourly observations into daily profiles =====

# Subtract 30 minutes to identify the market day and interval
interval_start = df["timestamp"] - pd.Timedelta(minutes=30)

# Market day: retain the date and set the time to midnight
df["day"] = interval_start.dt.normalize()

# Half-hour interval index: 0, 1, 2, ..., 47
df["period"] = (
    interval_start.dt.hour * 2
    + interval_start.dt.minute // 30
)

# Reshape to one row per day and one column per half-hour interval
daily_profiles = df.pivot(
    index="day",
    columns="period",
    values="nsw_demand"
).sort_index()

# Check that every day contains all 48 demand observations
assert list(daily_profiles.columns) == list(range(48)), "The half-hour interval indices are incomplete"
assert not daily_profiles.isna().any().any(), "Some days have missing half-hourly observations"

print("\n===== Daily profile summary =====")
print("Table shape:", daily_profiles.shape)
print("First day:", daily_profiles.index.min())
print("Last day:", daily_profiles.index.max())

print("\nFirst five intervals of the first three days:")
print(daily_profiles.iloc[:3, :5])

# ===== Plot the demand profile for the first day =====
import matplotlib.pyplot as plt

# Select the first day and its 48 demand observations
selected_day = daily_profiles.index[0]
daily_values = daily_profiles.loc[selected_day]

# Half-hour interval end times: 0.5, 1.0, ..., 24.0
hours = (daily_profiles.columns.to_numpy() + 1) / 2

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(hours, daily_values, marker="o", markersize=3)

ax.set_title(f"NSW demand profile: {selected_day:%Y-%m-%d}")
ax.set_xlabel("Interval end time (AEST)")
ax.set_ylabel("Demand (MW)")

ax.set_xlim(0, 24)
ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
ax.set_xticklabels([
    "00:00", "04:00", "08:00", "12:00",
    "16:00", "20:00", "24:00"
])

ax.grid(alpha=0.3)
fig.tight_layout()
save_figure(next(_figure_names))


# ===== Normalize each daily profile by its daily mean demand =====

# Each row is one day; axis=1 averages its 48 observations
daily_means = daily_profiles.mean(axis=1)

# Check that all denominators are positive
assert (daily_means > 0).all(), "Some days have non-positive mean demand"

# Divide each observation by the mean demand of its own day
normalized_profiles = daily_profiles.div(daily_means, axis=0)

print("\n===== Normalization summary =====")
print("Table shape:", normalized_profiles.shape)

# Compare the original and normalized values for the first five intervals
comparison = pd.DataFrame({
    "original_demand_MW": daily_profiles.loc[selected_day],
    "normalized_demand": normalized_profiles.loc[selected_day]
})

print("Mean demand of the first day (MW):", round(daily_means.loc[selected_day], 2))
print("\nFirst five intervals of the first day:")
print(comparison.head())

# After normalization, the mean of each daily profile should be close to 1
normalized_means = normalized_profiles.mean(axis=1)
print("\nMinimum daily mean after normalization:", normalized_means.min())
print("Maximum daily mean after normalization:", normalized_means.max())


# ===== Split the data chronologically =====

# Training data for PCA and clustering
train_profiles = normalized_profiles.loc[
    "2010-01-01":"2013-12-31"
].copy()

# Data for 2014
validation_profiles = normalized_profiles.loc[
    "2014-01-01":"2014-12-31"
].copy()

# Data for the historical simulation period
simulation_profiles = normalized_profiles.loc[
    "2015-01-01":"2026-10-31"
].copy()

print("\n===== Chronological split summary =====")
print("Training period:", train_profiles.shape)
print("Year 2014:", validation_profiles.shape)
print("Historical simulation period:", simulation_profiles.shape)

# Check that the splits cover all dates without omissions
assert (
    len(train_profiles)
    + len(validation_profiles)
    + len(simulation_profiles)
    == len(normalized_profiles)
), "Some dates are missing from the chronological splits"


# ===== PCA dimensionality reduction: fit on 2010-2013 only =====
from sklearn.decomposition import PCA

# Select enough principal components to explain more than 95% of training variance
pca = PCA(n_components=0.95, svd_solver="full")

# Fit PCA on the training period and transform the training data
X_train_pca = pca.fit_transform(train_profiles)

# Transform later years using the same fitted PCA
X_valid_pca = pca.transform(validation_profiles)
X_sim_pca = pca.transform(simulation_profiles)

print("\n===== PCA dimensionality reduction summary =====")
print("Original number of features:", train_profiles.shape[1])
print("Number of retained principal components:", pca.n_components_)
print("Transformed training data shape:", X_train_pca.shape)
print("Transformed 2014 data shape:", X_valid_pca.shape)
print("Transformed historical simulation data shape:", X_sim_pca.shape)

print("\nExplained variance ratio of each principal component:")
cumulative_ratio = 0.0

for i, ratio in enumerate(pca.explained_variance_ratio_, start=1):
    cumulative_ratio += ratio
    print(
        f"PC{i}: {ratio:.2%}, "
        f"cumulative:{cumulative_ratio:.2%}"
    )

# ===== Compare candidate numbers of clusters =====
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Store the comparison results and candidate clustering models
k_results = []
kmeans_candidates = {}

# Compare candidates using PCA-transformed data from 2010-2013 only
for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = kmeans.fit_predict(X_train_pca)

    # Calculate the silhouette score
    score = silhouette_score(X_train_pca, labels)

    # Count the number of days assigned to each cluster
    cluster_sizes = pd.Series(labels).value_counts()

    k_results.append({
        "k": k,
        "silhouette": score,
        "inertia": kmeans.inertia_,
        "min_cluster_days": int(cluster_sizes.min()),
        "max_cluster_days": int(cluster_sizes.max())
    })

    # Keep the fitted model for reuse after selecting k
    kmeans_candidates[k] = kmeans

    print(f"k={k} comparison complete")

k_results_df = pd.DataFrame(k_results)

print("\n===== Number-of-clusters comparison: training period only =====")
print(k_results_df.round(4).to_string(index=False))

# ===== Inspect the typical day profiles for k=2 =====

SELECTED_K = 2

# Reuse the model already fitted on the training period
kmeans = kmeans_candidates[SELECTED_K]

# Assign a cluster label to each training day
train_labels = pd.Series(
    kmeans.labels_,
    index=train_profiles.index,
    name="cluster"
)

# Calculate each cluster's mean normalized profile over the original 48 intervals
typical_profiles = train_profiles.groupby(train_labels).mean()

# Calculate the number and percentage of days in each cluster
cluster_counts = train_labels.value_counts().sort_index()

cluster_summary = pd.DataFrame({
    "days": cluster_counts,
    "share_percent": cluster_counts / len(train_profiles) * 100
})

print("\n===== Day-type distribution in the training period =====")
print(cluster_summary.round(2))

# Plot the two typical day profiles
fig, ax = plt.subplots(figsize=(10, 4))

for cluster_id in range(SELECTED_K):
    n_days = int(cluster_counts.loc[cluster_id])

    ax.plot(
        hours,
        typical_profiles.loc[cluster_id],
        linewidth=2,
        label=f"Cluster {cluster_id} (n={n_days})"
    )

ax.axhline(1.0, color="gray", linestyle="--", label="Daily mean")
ax.set_title("Typical day profiles: training period 2010-2013")
ax.set_xlabel("Interval end time (AEST)")
ax.set_ylabel("Demand / daily mean (unitless)")
ax.set_xlim(0, 24)

ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
ax.set_xticklabels([
    "00:00", "04:00", "08:00", "12:00",
    "16:00", "20:00", "24:00"
])

ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
save_figure(next(_figure_names))

# ===== Assign day types to all dates =====

# Apply the PCA and clustering models fitted on the training period
X_all_pca = pca.transform(normalized_profiles)
all_labels = kmeans.predict(X_all_pca)

# Build the daily day-type results table and retain its date index
daytype_results = pd.DataFrame(
    {"cluster": all_labels},
    index=normalized_profiles.index
)

daytype_results["year"] = daytype_results.index.year
daytype_results["month"] = daytype_results.index.month

daytype_names = {
    0: "Evening-peak",
    1: "Daytime-plateau"
}

# Count the days in each cluster by year
yearly_counts = pd.crosstab(
    daytype_results["year"],
    daytype_results["cluster"]
).reindex(columns=range(SELECTED_K), fill_value=0)

# Divide cluster counts by the observed days in each year and convert to percentages
yearly_shares = yearly_counts.div(
    yearly_counts.sum(axis=1),
    axis=0
) * 100

print("\n===== Annual day counts by day type =====")
print(yearly_counts)

print("\n===== Annual day-type shares (%) =====")
print(yearly_shares.round(2))

# Plot annual day-type shares as stacked bars
ax = yearly_shares.rename(columns=daytype_names).plot(
    kind="bar",
    stacked=True,
    figsize=(11, 5),
    color=["tab:blue", "tab:orange"]
)

ax.set_title("Day-type shares by year (2026: January-October)")
ax.set_xlabel("Year")
ax.set_ylabel("Share of observed days (%)")
ax.set_ylim(0, 100)
ax.legend(title="Day type", loc="upper left", bbox_to_anchor=(1.02, 1))
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
save_figure(next(_figure_names))

# ===== Matched-month comparison: January-October in every year =====

jan_oct_results = daytype_results.loc[
    daytype_results["month"] <= 10
].copy()

# Count days in each day type for January-October of every year
jan_oct_counts = pd.crosstab(
    jan_oct_results["year"],
    jan_oct_results["cluster"]
).reindex(columns=range(SELECTED_K), fill_value=0)

# Convert counts to percentage shares
jan_oct_shares = jan_oct_counts.div(
    jan_oct_counts.sum(axis=1),
    axis=0
) * 100

print("\n===== Matched-month comparison: January-October day-type shares (%) =====")
print(jan_oct_shares.round(2))

# Place the legend outside the plot to avoid obscuring the bars
ax = jan_oct_shares.rename(columns=daytype_names).plot(
    kind="bar",
    stacked=True,
    figsize=(11, 5),
    color=["tab:blue", "tab:orange"]
)

ax.set_title("Day-type shares: January-October in every year")
ax.set_xlabel("Year")
ax.set_ylabel("Share of January-October days (%)")
ax.set_ylim(0, 100)

ax.legend(
    title="Day type",
    loc="upper left",
    bbox_to_anchor=(1.02, 1)
)

ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_figure(next(_figure_names))

# ===== Input drift detection: distances and reference threshold =====

# Calculate each day's distance to both cluster centers
distances_to_centers = kmeans.transform(X_all_pca)

# Use the nearest-center distance as the daily anomaly score
daytype_results["distance"] = distances_to_centers.min(axis=1)

# Average the distances over the current day and the preceding six days
daytype_results["distance_7d"] = (
    daytype_results["distance"]
    .rolling(window=7, min_periods=7)
    .mean()
)

# Calibrate the threshold using 2014 data only
calibration_scores = daytype_results.loc[
    "2014-01-01":"2014-12-31",
    "distance_7d"
].dropna()

distance_threshold = calibration_scores.quantile(0.99)

print("\n===== Drift detection reference settings =====")
print("PCA and clustering fit period: 2010-2013")
print("Threshold calibration period: 2014")
print("Monitored statistic: trailing 7-day mean nearest-center distance")
print("Number of valid calibration days:", len(calibration_scores))
print("Median monitored statistic in 2014:", round(calibration_scores.median(), 4))
print("99th-percentile threshold:", round(distance_threshold, 4))

print("\nDistances for the first few days of 2015:")
print(
    daytype_results.loc[
        "2015-01-01":"2015-01-05",
        ["cluster", "distance", "distance_7d"]
    ].round(4)
)

# ===== Run the input drift detector chronologically =====

drift_monitor = daytype_results.loc[
    "2015-01-01":"2026-10-31"
].copy()

# The threshold was calibrated using 2014 data only
drift_monitor["above_threshold"] = (
    drift_monitor["distance_7d"] > distance_threshold
)

consecutive_high = 0
streak_lengths = []
alarm_flags = []

# Process each day using only the current and previous observations
for above_threshold in drift_monitor["above_threshold"]:
    if above_threshold:
        consecutive_high += 1
    else:
        consecutive_high = 0

    streak_lengths.append(consecutive_high)

    # Signal once, on the third day of each uninterrupted high-score run
    alarm_flags.append(consecutive_high == 3)

drift_monitor["consecutive_high"] = streak_lengths
drift_monitor["drift_alarm"] = alarm_flags

# Collect alarm dates and the earliest affected forecast dates
alarm_table = drift_monitor.loc[
    drift_monitor["drift_alarm"],
    ["distance", "distance_7d", "consecutive_high"]
].copy()

alarm_table.index.name = "signal_day"
alarm_table["effective_from"] = (
    alarm_table.index + pd.Timedelta(days=1)
)

print("\n===== Online input drift detection =====")
print("Simulation period: 2015-01-01 to 2026-10-31")
print("Threshold:", round(distance_threshold, 4))
print("Required consecutive days above threshold: 3")
print("Number of alarms:", len(alarm_table))

print("\nFirst 10 monitored days:")
print(
    drift_monitor[
        ["distance_7d", "above_threshold",
         "consecutive_high", "drift_alarm"]
    ].head(10).round(4)
)

print("\nFirst 20 alarms:")

print(
    alarm_table.head(20).to_string(
        float_format=lambda value: f"{value:.4f}"
    )
)

# ===== Summarize drift monitoring results by year =====

annual_drift_summary = drift_monitor.groupby(
    drift_monitor.index.year
).agg(
    mean_distance=("distance", "mean"),
    above_threshold_days=("above_threshold", "sum"),
    above_threshold_percent=(
        "above_threshold",
        lambda values: values.mean() * 100
    ),
    alarms=("drift_alarm", "sum")
)

annual_drift_summary.index.name = "year"

print("\n===== Annual input drift summary =====")
print(annual_drift_summary.round(4).to_string())

# ===== Plot the monitored statistic, threshold and alarms =====

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    drift_monitor.index,
    drift_monitor["distance_7d"],
    color="tab:blue",
    linewidth=1,
    label="Trailing 7-day mean distance"
)

ax.axhline(
    distance_threshold,
    color="tab:orange",
    linestyle="--",
    label="Fixed threshold calibrated on 2014"
)

ax.scatter(
    alarm_table.index,
    alarm_table["distance_7d"],
    color="tab:red",
    marker="v",
    s=25,
    label=f"Alarm dates (n={len(alarm_table)})",
    zorder=3
)

ax.set_title("Online input drift monitoring: 2015-2026")
ax.set_xlabel("Market day")
ax.set_ylabel("Distance in retained PCA space (unitless)")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

fig.tight_layout()
save_figure(next(_figure_names))

# ===== Interpret day types using training-period calendar patterns =====

train_calendar = pd.DataFrame({
    "cluster": train_labels
})

train_calendar["month"] = train_calendar.index.month
train_calendar["day_group"] = [
    "Mon-Fri" if weekday < 5 else "Sat-Sun"
    for weekday in train_calendar.index.day_of_week
]

# Within each month, calculate the percentage of days in each cluster
monthly_type_shares = pd.crosstab(
    train_calendar["month"],
    train_calendar["cluster"],
    normalize="index"
).reindex(columns=range(SELECTED_K), fill_value=0) * 100

# Within each calendar group, calculate the day-type percentages
weekday_type_shares = pd.crosstab(
    train_calendar["day_group"],
    train_calendar["cluster"],
    normalize="index"
).reindex(
    index=["Mon-Fri", "Sat-Sun"],
    columns=range(SELECTED_K),
    fill_value=0
) * 100

print("\n===== Training-period day-type shares by month (%) =====")
print(
    monthly_type_shares.rename(
        columns=daytype_names
    ).round(2).to_string()
)

print("\n===== Training-period day-type shares by calendar group (%) =====")
print(
    weekday_type_shares.rename(
        columns=daytype_names
    ).round(2).to_string()
)

# ===== Export reproducible P4 results =====
import hashlib
import platform
import json
import joblib
import numpy as np
import sklearn

tables_dir = OUTPUT_DIR / "tables"
artifacts_dir = OUTPUT_DIR / "artifacts"
tables_dir.mkdir(parents=True, exist_ok=True)
artifacts_dir.mkdir(parents=True, exist_ok=True)


def export_table(frame, name):
    frame.to_csv(tables_dir / f"{name}.csv", index=True)


daily_export = daytype_results.copy()
daily_export["day_type"] = daily_export["cluster"].map(daytype_names)
daily_export["daily_mean_MW"] = daily_means
daily_export["available_at"] = daily_export.index + pd.Timedelta(days=1)
daily_export = daily_export.join(
    drift_monitor[["above_threshold", "consecutive_high", "drift_alarm"]]
)
daily_export["above_threshold"] = daily_export["above_threshold"].astype("boolean")
daily_export["drift_alarm"] = daily_export["drift_alarm"].astype("boolean")
daily_export["consecutive_high"] = daily_export["consecutive_high"].astype("Int64")
daily_export.index.name = "day"
export_table(daily_export, "daily_daytypes_and_drift")
daily_export.to_parquet(tables_dir / "daily_daytypes_and_drift.parquet")
export_table(daily_profiles, "daily_profiles_raw_MW")
export_table(normalized_profiles, "daily_profiles_normalized")
export_table(k_results_df.set_index("k"), "cluster_selection")
export_table(cluster_summary, "training_cluster_summary")
export_table(typical_profiles, "training_typical_profiles_normalized")
export_table(yearly_counts, "annual_daytype_counts")
export_table(yearly_shares, "annual_daytype_shares_percent")
export_table(jan_oct_shares, "jan_oct_daytype_shares_percent")
export_table(monthly_type_shares, "training_month_daytype_shares_percent")
export_table(weekday_type_shares, "training_weekgroup_daytype_shares_percent")
export_table(alarm_table, "input_drift_alarms")
export_table(annual_drift_summary, "annual_input_drift")

pca_variance = pd.DataFrame({
    "component": np.arange(1, pca.n_components_ + 1),
    "explained_variance_ratio": pca.explained_variance_ratio_,
    "cumulative_explained_variance_ratio": np.cumsum(pca.explained_variance_ratio_)
}).set_index("component")
export_table(pca_variance, "pca_explained_variance")
export_table(pd.DataFrame(pca.components_, columns=range(48)), "pca_components")

monthly_drift = drift_monitor.groupby(pd.Grouper(freq="MS")).agg(
    mean_distance=("distance", "mean"),
    mean_distance_7d=("distance_7d", "mean"),
    above_threshold_percent=("above_threshold", lambda x: x.mean() * 100),
    alarms=("drift_alarm", "sum"),
    days=("distance", "size")
)
export_table(monthly_drift, "monthly_input_drift")
calibration_by_month = calibration_scores.groupby(calibration_scores.index.month).agg(
    ["count", "mean", "median", "max"]
)
export_table(calibration_by_month, "calibration_2014_by_month")

config = {
    "schema_version": 1,
    "target_region": "NSW",
    "market_time": "AEST, UTC+10, no daylight saving",
    "timestamp_convention": "Interval end; market day = (timestamp - 30 minutes).date",
    "profile": "48 NSW demand values, divided by that day's mean",
    "fit_period": ["2010-01-01", "2013-12-31"],
    "calibration_period": ["2014-01-01", "2014-12-31"],
    "simulation_period": ["2015-01-01", "2026-10-31"],
    "pca_variance_target": 0.95,
    "pca_components": int(pca.n_components_),
    "retained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "k": SELECTED_K,
    "k_candidates": list(range(2, 9)),
    "kmeans_random_state": 42,
    "kmeans_n_init": 20,
    "distance": "Euclidean nearest-center distance in unwhitened retained PCA space",
    "window_days": 7,
    "threshold_quantile": 0.99,
    "threshold": float(distance_threshold),
    "consecutive_days": 3,
    "alarm_rule": "One alarm on day 3 of each uninterrupted above-threshold run; reset on a day at or below threshold",
    "signal_availability": "After the end of market day D; earliest affected forecast is D+1",
    "state_start_day": "2014-12-31",
    "initial_distances": daytype_results.loc[
        "2014-12-26":"2014-12-31", "distance"
    ].tolist(),
    "cluster_names": {str(key): value for key, value in daytype_names.items()},
    "python_version": platform.python_version(),
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "sklearn_version": sklearn.__version__,
    "dataset_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
}
(artifacts_dir / "detector_config.json").write_text(
    json.dumps(config, indent=2), encoding="utf-8"
)
joblib.dump({"pca": pca, "kmeans": kmeans}, artifacts_dir / "daytype_models.joblib")

# ===== Additional evidence figures =====
fig, ax = plt.subplots(figsize=(8, 4))
components = pca_variance.index
ax.bar(components, pca_variance["explained_variance_ratio"] * 100,
       label="Individual component")
ax.plot(components, pca_variance["cumulative_explained_variance_ratio"] * 100,
        marker="o", color="tab:orange", label="Cumulative")
ax.axhline(95, color="gray", linestyle="--", label="95% target")
ax.set(xlabel="Principal component", ylabel="Explained training variance (%)",
       title="PCA selection on normalized 2010-2013 profiles", ylim=(0, 103))
ax.set_xticks(components)
ax.legend(loc="center right")
ax.grid(axis="y", alpha=0.25)
save_figure("06_pca_variance")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(k_results_df["k"], k_results_df["silhouette"], marker="o")
axes[0].axvline(SELECTED_K, color="tab:orange", linestyle="--", label="Selected k=2")
axes[0].set(xlabel="Number of clusters (k)", ylabel="Silhouette score (unitless)",
            title="Training-period silhouette scores")
axes[0].legend()
axes[1].plot(k_results_df["k"], k_results_df["inertia"], marker="o")
axes[1].set(xlabel="Number of clusters (k)", ylabel="Within-cluster sum of squares",
            title="Training-period inertia")
for axis in axes:
    axis.set_xticks(k_results_df["k"])
    axis.grid(alpha=0.25)
save_figure("07_cluster_selection")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
monthly_type_shares.rename(columns=daytype_names).plot(
    ax=axes[0], marker="o", color=["tab:blue", "tab:orange"]
)
axes[0].set(xlabel="Month", ylabel="Share within month (%)", ylim=(0, 103),
            title="Training-period monthly composition")
axes[0].set_xticks(range(1, 13))
weekday_type_shares.rename(columns=daytype_names).plot(
    ax=axes[1], kind="bar", stacked=True, color=["tab:blue", "tab:orange"], rot=0
)
axes[1].set(xlabel="Calendar group (public holidays not excluded)",
            ylabel="Share within calendar group (%)", ylim=(0, 103),
            title="Training-period calendar composition")
axes[0].legend(loc="center right")
axes[1].legend().remove()
for axis in axes:
    axis.grid(axis="y", alpha=0.25)
save_figure("08_training_calendar_patterns")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
eras = [(2010, 2013), (2015, 2018), (2019, 2022), (2023, 2025), (2026, 2026)]
era_summary = []
for first_year, last_year in eras:
    selected = ((daily_profiles.index.year >= first_year)
                & (daily_profiles.index.year <= last_year)
                & (daily_profiles.index.month <= 10))
    label = str(first_year) if first_year == last_year else f"{first_year}-{last_year}"
    axes[0].plot(hours, daily_profiles.loc[selected].mean(), label=label)
    axes[1].plot(hours, normalized_profiles.loc[selected].mean(), label=label)
    era_summary.append({"era": label, "months": "January-October",
                        "days": int(selected.sum()),
                        "mean_daily_demand_MW": float(daily_means.loc[selected].mean())})
axes[0].set(ylabel="Demand (MW)", title="Mean raw profiles: matched months")
axes[1].set(ylabel="Demand / daily mean (unitless)",
            title="Mean normalized profiles: matched months")
for axis in axes:
    axis.set_xlabel("Interval end time (AEST)")
    axis.set_xticks([0, 4, 8, 12, 16, 20, 24])
    axis.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"])
    axis.grid(alpha=0.25)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), title="January-October")
save_figure("09_profiles_across_eras")
export_table(pd.DataFrame(era_summary).set_index("era"), "matched_month_era_summary")

# ===== Historical context only: never used to fit or calibrate the detector =====
events = [
    {"event": "Five-Minute Settlement commenced", "start": "2021-10-01", "end": "2021-10-01",
     "source_url": "https://www.aemo.com.au/initiatives/major-programs/past-major-programs/five-minute-settlement/5ms-program-management/5ms-commencement",
     "interpretation_limit": "Settlement reform is primarily price-market context; released observations remain half-hourly. It does not directly establish a change in demand shape."},
    {"event": "Q4 2021 distributed PV and low operational demand", "start": "2021-10-01", "end": "2021-12-31",
     "source_url": "https://www.aemo.com.au/newsroom/media-release/q4-qed_renewables-drive-new-records-in-volatile-december-quarter",
     "interpretation_limit": "AEMO reports distributed PV, weather and lower operational demand. A quarterly trend has no single onset date and does not attribute an individual alarm."},
    {"event": "NEM spot-market suspension", "start": "2022-06-15", "end": "2022-06-15",
     "source_url": "https://aemo.com.au/newsroom/media-release/aemo-suspends-nem-wholesale-market",
     "interpretation_limit": "AEMO suspended the spot market from 14:05 AEST. This is supply and price-market context, not proof that a demand-only detector should signal."},
    {"event": "Liddell Power Station retirement", "start": "2023-04-28", "end": "2023-04-28",
     "source_url": "https://www.agl.com.au/about-agl/news-centre/2023/april/agls-liddell-power-station-closes-after-52-years-of-operation",
     "interpretation_limit": "AGL confirms retirement on this date. A supply-side change cannot by itself explain a demand-profile distance; persistent elevated scores need not generate a new alarm."},
    {"event": "Q4 2024 rooftop solar and minimum operational demand records", "start": "2024-10-01", "end": "2024-12-31",
     "source_url": "https://www.aemo.com.au/newsroom/media-release/national-electricity-market-hits-new-demand-and-renewable-energy-records-in-december-quarter",
     "interpretation_limit": "AEMO reports higher rooftop solar and minimum demand records including NSW. This supports a plausible mechanism, not causal attribution of this detector's trend."}
]
event_rows = []
for event in events:
    start, end = pd.Timestamp(event["start"]), pd.Timestamp(event["end"])
    window = drift_monitor.loc[start:end]
    nearby = alarm_table.loc[start - pd.Timedelta(days=30):end + pd.Timedelta(days=30)]
    row = dict(event)
    row.update({
        "context_only_not_model_input": True,
        "review_window": "Event period plus/minus 30 days; descriptive, not a hypothesis test",
        "alarms_in_review_window": len(nearby),
        "signal_days_in_review_window": "; ".join(nearby.index.strftime("%Y-%m-%d")),
        "mean_distance_7d_in_event_period": float(window["distance_7d"].mean()),
        "percent_days_above_threshold_in_event_period": float(window["above_threshold"].mean() * 100)
    })
    event_rows.append(row)
export_table(pd.DataFrame(event_rows).set_index("event"), "market_event_context")

# ===== Optional retrospective comparison with teammates' frozen predictions =====
if args.predictions is not None:
    predictions_path = args.predictions.resolve()
    predictions = (pd.read_parquet(predictions_path)
                   if predictions_path.suffix.lower() == ".parquet"
                   else pd.read_csv(predictions_path))
    required = {"timestamp", "model"}
    if not required.issubset(predictions.columns):
        raise ValueError("Prediction data must include timestamp and model columns")
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
    if predictions["timestamp"].isna().any() or predictions["timestamp"].dt.tz is not None:
        raise ValueError("Use non-missing, timezone-naive timestamps in market time (AEST)")
    if args.model is not None:
        predictions = predictions.loc[predictions["model"] == args.model].copy()
    if predictions.empty:
        raise ValueError("No prediction rows remain after model selection")
    if predictions.duplicated(["timestamp", "model"]).any():
        raise ValueError("Prediction data must have unique (timestamp, model) rows")
    predictions["day"] = (predictions["timestamp"] - pd.Timedelta(minutes=30)).dt.normalize()
    predictions = predictions.loc[predictions["day"].between("2015-01-01", "2026-10-31")].copy()
    if predictions.empty:
        raise ValueError("No predictions overlap the historical simulation period")
    has_demand = {"y_true", "y_pred"}.issubset(predictions.columns)
    has_price = {"c_true", "c_pred"}.issubset(predictions.columns)
    if not (has_demand or has_price):
        raise ValueError("Include y_true/y_pred, c_true/c_pred, or both target pairs")
    predictions["demand_ape_percent"] = np.nan
    predictions["price_correct_percent"] = np.nan
    if has_demand:
        truth = pd.to_numeric(predictions["y_true"], errors="raise")
        estimate = pd.to_numeric(predictions["y_pred"], errors="raise")
        valid = truth.notna() & estimate.notna()
        if ((truth[valid] <= 0).any() or not np.isfinite(truth[valid]).all()
                or not np.isfinite(estimate[valid]).all()):
            raise ValueError("Observed demand must be positive; demand values must be finite")
        predictions.loc[valid, "demand_ape_percent"] = (
            (truth[valid] - estimate[valid]).abs() / truth[valid] * 100
        )
    if has_price:
        truth = pd.to_numeric(predictions["c_true"], errors="raise")
        estimate = pd.to_numeric(predictions["c_pred"], errors="raise")
        valid = truth.notna() & estimate.notna()
        if not truth[valid].isin([0, 1]).all() or not estimate[valid].isin([0, 1]).all():
            raise ValueError("Price-direction classes must be 0 or 1")
        predictions.loc[valid, "price_correct_percent"] = (
            truth[valid].eq(estimate[valid]).astype(float) * 100
        )
    joined = predictions.merge(
        daily_export.reset_index(), on="day", how="left", validate="many_to_one"
    )
    if joined["cluster"].isna().any():
        raise ValueError("Some prediction dates do not match the released data")
    joined["month_start"] = joined["day"].dt.to_period("M").dt.to_timestamp()
    monthly_errors = joined.groupby(["model", "month_start"]).agg(
        demand_MAPE_percent=("demand_ape_percent", "mean"),
        price_accuracy_percent=("price_correct_percent", "mean"),
        demand_intervals=("demand_ape_percent", "count"),
        price_intervals=("price_correct_percent", "count"),
        observed_days=("day", "nunique")
    ).join(monthly_drift, on="month_start")
    shares = daytype_results.groupby(pd.Grouper(freq="MS"))["cluster"].apply(
        lambda x: x.eq(0).mean() * 100
    ).rename("evening_peak_share_percent")
    monthly_errors = monthly_errors.join(shares, on="month_start")
    by_type_errors = joined.groupby(["model", "cluster"]).agg(
        demand_MAPE_percent=("demand_ape_percent", "mean"),
        price_accuracy_percent=("price_correct_percent", "mean"),
        demand_intervals=("demand_ape_percent", "count"),
        price_intervals=("price_correct_percent", "count")
    )
    export_table(monthly_errors, "frozen_monthly_errors_and_input_drift")
    export_table(by_type_errors, "frozen_errors_by_daytype")
    joined.to_parquet(tables_dir / "frozen_predictions_with_daytypes.parquet", index=False)
    for model_number, model_name in enumerate(joined["model"].unique(), start=1):
        model_monthly = monthly_errors.xs(model_name, level="model")
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        axes[0].plot(model_monthly.index, model_monthly["demand_MAPE_percent"])
        axes[0].set(ylabel="Demand MAPE (%)", title=f"Frozen model: {model_name}")
        axes[1].plot(model_monthly.index, model_monthly["price_accuracy_percent"])
        axes[1].set_ylabel("Price accuracy (%)")
        axes[2].plot(model_monthly.index, model_monthly["mean_distance_7d"])
        axes[2].axhline(distance_threshold, color="tab:orange", linestyle="--")
        axes[2].set(ylabel="Mean monitored distance", xlabel="Month")
        for axis in axes:
            axis.grid(alpha=0.25)
        save_figure(f"10_frozen_model_comparison_{model_number}")
    prediction_status = "Prediction comparison exported; coverage counts must be checked before interpretation"
else:
    prediction_status = "Pending: teammates' frozen predictions were not supplied"
    pd.DataFrame(columns=["timestamp", "model", "y_true", "y_pred", "c_true", "c_pred"]).to_csv(
        tables_dir / "teammate_prediction_schema.csv", index=False
    )

run_summary = {
    "status": "P4 independent numerical analysis completed",
    "days": int(len(daily_profiles)),
    "intervals_per_day": 48,
    "principal_components": int(pca.n_components_),
    "retained_variance_percent": float(pca.explained_variance_ratio_.sum() * 100),
    "selected_k": SELECTED_K,
    "training_cluster_counts": {str(k): int(v) for k, v in cluster_counts.items()},
    "threshold": float(distance_threshold),
    "alarms": int(len(alarm_table)),
    "first_signal_day": str(alarm_table.index.min().date()) if len(alarm_table) else None,
    "prediction_comparison": prediction_status,
    "output_directory": str(OUTPUT_DIR),
    "dataset_sha256": config["dataset_sha256"]
}
(OUTPUT_DIR / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
print("\n===== P4 export complete =====")
print(json.dumps(run_summary, indent=2))
print("Figures: PNG and SVG files in the figures directory")
print("Tables: CSV and Parquet files in the tables directory")
print("Detector models and settings: artifacts directory")
