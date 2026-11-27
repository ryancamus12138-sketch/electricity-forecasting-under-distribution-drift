"""P2 step 4: deeper analysis for the report (needs outputs/p2_frozen_predictions.parquet from step 2).
Usage: python 04_analysis.py path/to/nem_weather_halfhourly_2010_2026.csv   (~2 min)

A) Predicted vs observed over time: the hottest 2014 validation week and the worst 2025 week.
B) Where the frozen model degrades: error and bias by time of day, 2015-2016 vs 2024-2026
   (rooftop solar lowers midday operational demand -> frozen models over-predict at midday).
C) MAPE / MAE / bias by year for frozen models and baselines; monthly MAPE (no intervals, P5 adds CIs).
D) Feature ablation on Stage 1 (train 2010-2013, validate 2014): drop one feature group at a time.
E) Same split: does adding VIC / QLD demand from day D improve 2014 MAPE?

Outputs (p2/outputs/):
  week_valid_2014.png, week_worst_2025.png
  error_by_period_era.csv / .png
  frozen_by_year_full.csv, frozen_monthly.csv / .png, frozen_monthly_mae.csv
  midday_summary.csv, months_lgbm_worse_than_yesterday.csv
  ablation.csv, other_states.csv
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from demand_features import build_table, feature_names
from p2_models import DEFAULT_PARAMS, make_model

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
NAMES = {"lgbm": "LightGBM", "ridge": "Ridge", "baseline_yesterday": "Baseline: yesterday",
         "baseline_lastweek": "Baseline: last week"}


def mape(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) / np.asarray(y)) * 100)


P = pd.read_parquet(os.path.join(OUT, "p2_frozen_predictions.parquet"))
P["day"] = (P.timestamp - pd.Timedelta("30min")).dt.normalize()
P["year"] = P.day.dt.year
P["period"] = ((P.timestamp - pd.Timedelta("30min")) - P.day) // pd.Timedelta("30min")
P["ape"] = 100 * (P.y_true - P.y_pred).abs() / P.y_true
P["err"] = P.y_pred - P.y_true                       # > 0 means over-prediction
W = P.pivot_table(index="timestamp", columns="model", values="y_pred")
Y = P[P.model == "lgbm"].set_index("timestamp").y_true


# ---------------- A) predicted vs observed ----------------
def plot_week(start, title, fname):
    sl = slice(pd.Timestamp(start) + pd.Timedelta("30min"), pd.Timestamp(start) + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(Y.loc[sl].index, Y.loc[sl], color="k", lw=2, label="Observed")
    for m, ls in (("lgbm", "-"), ("ridge", "-"), ("baseline_yesterday", "--")):
        ax.plot(W.loc[sl].index, W.loc[sl, m], ls=ls, label=NAMES[m])
    ax.set_xlabel("Time (AEST)"); ax.set_ylabel("NSW demand (MW)"); ax.set_title(title)
    ax.legend(ncol=4, fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)


v14 = P[(P.split == "valid") & (P.model == "lgbm")]
hot_day = v14.groupby("day").y_true.max().idxmax()                  # 2014 peak-demand day
start14 = hot_day - pd.Timedelta(days=hot_day.day_of_week)            # Monday of that week
plot_week(start14, f"Validation 2014 (models trained 2010-2013): week of {start14.date()}", "week_valid_2014.png")

s25 = P[(P.model == "lgbm") & (P.year == 2025)].copy()
s25["week"] = s25.day - pd.to_timedelta(s25.day.dt.day_of_week, unit="D")
wk = s25.groupby("week").ape.mean()
worst = wk[wk.index.day_of_week == 0].idxmax()
plot_week(worst, f"Frozen models in 2025 (trained 2010-2014): worst week {worst.date()} "
                 f"(LightGBM MAPE {wk[worst]:.1f}%)", "week_worst_2025.png")

# ---------------- B) error by time of day, early vs late era ----------------
S = P[P.split == "simulation"].copy()
S["era"] = np.where(S.year <= 2016, "2015-2016", np.where(S.year >= 2024, "2024-2026", "mid"))
E = S[S.era != "mid"]
by = E.groupby(["model", "era", "period"]).agg(mape=("ape", "mean"), bias_mw=("err", "mean")).reset_index()
by.round(2).to_csv(os.path.join(OUT, "error_by_period_era.csv"), index=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
hours = np.arange(48) / 2 + 0.5
for m, c in (("lgbm", "C0"), ("baseline_yesterday", "C2")):
    for era, ls in (("2015-2016", ":"), ("2024-2026", "-")):
        g = by[(by.model == m) & (by.era == era)].sort_values("period")
        axs[0].plot(hours, g.mape, color=c, ls=ls, label=f"{NAMES[m]}, {era}")
        axs[1].plot(hours, g.bias_mw, color=c, ls=ls, label=f"{NAMES[m]}, {era}")
axs[0].set_ylabel("MAPE (%)"); axs[1].set_ylabel("Mean error, predicted - observed (MW)")
axs[1].axhline(0, color="k", lw=0.8)
for a in axs:
    a.set_xlabel("Hour of day (end of half-hour, AEST)")
axs[0].legend(fontsize=7); fig.suptitle("Frozen LightGBM by time of day: early vs recent years")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "error_by_period_era.png"), dpi=150)
mid = by[(by.model == "lgbm") & by.period.between(21, 28)]        # about 11:00-14:30
midday = mid.groupby("era")[["mape", "bias_mw"]].mean().round(1)
midday.to_csv(os.path.join(OUT, "midday_summary.csv"))   # 11:00-14:30 numbers quoted in the report
print("Frozen LightGBM around midday (11:00-14:30), mean over half-hours:\n", midday.to_string())

# ---------------- C) by year (MAPE, MAE, bias) and by month ----------------
yr = S.groupby(["year", "model"]).agg(mape=("ape", "mean"), mae=("err", lambda e: e.abs().mean()),
                                      bias_mw=("err", "mean")).unstack("model").round(2)
yr.to_csv(os.path.join(OUT, "frozen_by_year_full.csv"))
print("\nFrozen models by year:\n", yr.to_string())
S["month"] = S.day.dt.to_period("M").dt.to_timestamp()
mo = S.groupby(["month", "model"]).ape.mean().unstack("model")
mo.round(3).to_csv(os.path.join(OUT, "frozen_monthly.csv"))
mo_mae = S.assign(ae=S.err.abs()).groupby(["month", "model"]).ae.mean().unstack("model")
mo_mae.round(1).to_csv(os.path.join(OUT, "frozen_monthly_mae.csv"))   # spec: MAPE and MAE for every period
lose_mask = mo["lgbm"] > mo["baseline_yesterday"]
lose = lose_mask.sum()
mo[lose_mask].round(3).to_csv(os.path.join(OUT, "months_lgbm_worse_than_yesterday.csv"))
print(f"\nMonths where frozen LightGBM is worse than baseline yesterday: {lose} of {len(mo)}")
fig, ax = plt.subplots(figsize=(10, 3.8))
for m in ("lgbm", "ridge", "baseline_yesterday"):
    ax.plot(mo.index, mo[m], label=NAMES[m], ls="--" if m.startswith("baseline") else "-")
ax.set_xlabel("Month"); ax.set_ylabel("MAPE (%)")
ax.set_title("Frozen models by month, 2015-2026 (confidence intervals: see P5)")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "frozen_monthly.png"), dpi=150)

# ---------------- D) feature ablation (Stage 1 data only) ----------------
df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"], index_col="timestamp").sort_index()
t = build_table(df)
cols = feature_names(t)
t = t.dropna(subset=["y"] + cols)
tr, va = t[t.day.dt.year <= 2013], t[t.day.dt.year == 2014]
groups = {
    "lagged demand": ["lag1", "lag7", "lag2", "mean7_slot", "day_mean_lag1", "day_max_lag1", "shape_lag1"],
    "weather (D+1)": ["syd_temp", "heat_deg", "cool_deg", "tmax", "tmin", "dtemp", "dtmax", "syd_rh",
                      "syd_cloud", "syd_solar", "dsolar", "bne_temp", "mel_temp"],
    "calendar": ["dow", "holiday", "weekend_or_hol", "prev_weekend_or_hol", "doy_sin", "doy_cos",
                 "period", "per_sin", "per_cos"],
    "holidays only": ["holiday", "weekend_or_hol", "prev_weekend_or_hol"],
}
rows = []
for name in ("lgbm", "ridge"):
    for label, drop in [("all features", [])] + list(groups.items()):
        use = [c for c in cols if c not in drop]
        m = make_model(name, use, DEFAULT_PARAMS[name])
        m.fit(tr[use], tr.y)
        rows.append({"model": name, "dropped": label, "n_features": len(use), "val_mape_2014": mape(va.y, m.predict(va[use]))})
        print(rows[-1])
ab = pd.DataFrame(rows)
ab["change_vs_all"] = ab.val_mape_2014 - ab.groupby("model").val_mape_2014.transform("first")
ab.round(3).to_csv(os.path.join(OUT, "ablation.csv"), index=False)
print("\nAblation (2014 MAPE %, + = worse without the group):\n", ab.round(3).to_string(index=False))

# ---------------- E) do VIC / QLD market data help? (Stage 1 data only) ----------------
# Adds other states' demand from day D (same half-hour and daily mean) to the 29 NSW features
# and compares 2014 MAPE. Only data up to the end of day D is used (shift by one market day).
days_all = (df.index - pd.Timedelta("30min")).normalize()
extra = pd.DataFrame(index=df.index)
for st in ("vic", "qld"):
    col = f"{st}_demand"
    extra[f"{st}_lag1"] = df[col].shift(48)                                        # same half-hour, day D
    extra[f"{st}_day_mean_lag1"] = df[col].groupby(days_all).transform("mean").shift(48)
t2 = build_table(df).join(extra)
t2 = t2.dropna(subset=["y"] + cols + list(extra.columns))
tr2, va2 = t2[t2.day.dt.year <= 2013], t2[t2.day.dt.year == 2014]
rows = []
for name in ("lgbm", "ridge"):
    for label, use in [("NSW only (29)", cols), ("+ VIC/QLD demand (33)", cols + list(extra.columns))]:
        m = make_model(name, use, DEFAULT_PARAMS[name])
        m.fit(tr2[use], tr2.y)
        rows.append({"model": name, "features": label, "val_mape_2014": mape(va2.y, m.predict(va2[use]))})
        print(rows[-1])
os_df = pd.DataFrame(rows)
os_df["change_vs_nsw_only"] = os_df.val_mape_2014 - os_df.groupby("model").val_mape_2014.transform("first")
os_df.round(3).to_csv(os.path.join(OUT, "other_states.csv"), index=False)
print("\nOther states (2014 MAPE %, + = worse with VIC/QLD):\n", os_df.round(3).to_string(index=False))
