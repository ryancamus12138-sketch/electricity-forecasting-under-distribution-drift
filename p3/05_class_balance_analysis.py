"""P3 step 5: class balance, changing class proportions and why the frozen models degrade.
Usage: python 05_class_balance_analysis.py path/to/csv      (run 04_export_for_p5.py first)

Outputs (p3/outputs/):
  recall_by_year.png / .csv          recall of class 0 and class 1 per year (frozen models, baseline)
  share_vs_gain_monthly.png / .csv   monthly class-1 share vs LightGBM gain over the baseline
  class_weight_frozen.csv            frozen LightGBM / LogReg with and without class_weight, 2015-2026
  post_spike_days.csv                days after a price spike vs other days
  acc_vs_balacc_by_year.csv          accuracy vs balanced accuracy (frozen LightGBM)
  input_shift_by_year.png / .csv     yearly mean of key inputs: values never seen in 2010-2014
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p3_api import fit, load_csv, predict
from price_features import build_table

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def recall(y, p, c):
    y, p = np.asarray(y), np.asarray(p)
    return np.mean(p[y == c] == c) * 100 if np.any(y == c) else np.nan


def balacc(y, p):
    return np.nanmean([recall(y, p, 0), recall(y, p, 1)])


def acc(y, p):
    return np.mean(np.asarray(y) == np.asarray(p)) * 100


df = load_csv(sys.argv[1])
P = pd.read_parquet(os.path.join(OUT, "p3_frozen_predictions.parquet"))
P = P[P.split == "simulation"].copy()
P["day"] = (P.timestamp - pd.Timedelta("30min")).dt.normalize()
P["year"], P["month"] = P.day.dt.year, P.day.dt.to_period("M")
NAMES = {"lgbm": "LightGBM", "logreg": "Logistic Regression", "baseline_yesterday": "Baseline: yesterday"}

# ---- 1) recall per class per year ----
rows = []
for (m, yr), g in P[P.model.isin(NAMES)].groupby(["model", "year"]):
    rows.append({"model": m, "year": yr, "class1_share": g.c_true.mean() * 100,
                 "recall_0": recall(g.c_true, g.c_pred, 0), "recall_1": recall(g.c_true, g.c_pred, 1),
                 "pred1_share": g.c_pred.mean() * 100})
R = pd.DataFrame(rows)
R.round(1).to_csv(os.path.join(OUT, "recall_by_year.csv"), index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, c in zip(axes, (0, 1)):
    for m, lab in NAMES.items():
        r = R[R.model == m]
        ax.plot(r.year, r[f"recall_{c}"], marker="o", label=lab, ls="--" if "baseline" in m else "-")
    ax.set_title(f"Recall of class {c} ({'price down' if c == 0 else 'price up'})")
    ax.set_xlabel("Year"); ax.set_ylabel("Recall (%)")
axes[0].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "recall_by_year.png"), dpi=150)

# ---- 2) monthly class-1 share vs gain over baseline ----
mon = []
for mth, g in P.groupby("month"):
    gl, gb = g[g.model == "lgbm"], g[g.model == "baseline_yesterday"]
    mon.append({"month": str(mth), "class1_share": gl.c_true.mean() * 100,
                "lgbm_balacc": balacc(gl.c_true, gl.c_pred), "base_balacc": balacc(gb.c_true, gb.c_pred)})
M = pd.DataFrame(mon)
M["gain"] = M.lgbm_balacc - M.base_balacc
M.round(2).to_csv(os.path.join(OUT, "share_vs_gain_monthly.csv"), index=False)
r_gain = np.corrcoef(M.class1_share, M.gain)[0, 1]
r_lgbm = np.corrcoef(M.class1_share, M.lgbm_balacc)[0, 1]
fig, ax = plt.subplots(figsize=(6.5, 4))
sc = ax.scatter(M.class1_share, M.gain, c=pd.PeriodIndex(M.month, freq="M").year, cmap="viridis", s=18)
fig.colorbar(sc, label="Year")
ax.axhline(0, c="grey", lw=1)
ax.set_xlabel("Class 1 share in the month (%)")
ax.set_ylabel("LightGBM gain over baseline (pp)")
ax.set_title(f"Monthly class balance vs gain (r = {r_gain:.2f})")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "share_vs_gain_monthly.png"), dpi=150)

# ---- 3) class_weight on the frozen models (selected setting vs the alternative) ----
cw_rows = []
fit_df = df.loc[:"2015-01-01 00:00"]
for name, settings in (("lgbm", ["balanced", None]), ("logreg", [None, "balanced"])):
    from p3_models import DEFAULT_PARAMS
    for cw in settings:
        p = dict(DEFAULT_PARAMS[name], class_weight=cw)
        out = predict(fit(fit_df, name, p), df, "2015-01-01", "2026-10-31")
        cw_rows.append({"model": name, "class_weight": str(cw), "balacc": balacc(out.c_true, out.c_pred),
                        "acc": acc(out.c_true, out.c_pred), "recall_0": recall(out.c_true, out.c_pred, 0),
                        "recall_1": recall(out.c_true, out.c_pred, 1), "pred1_share": out.c_pred.mean() * 100})
CW = pd.DataFrame(cw_rows).round(2)
CW.to_csv(os.path.join(OUT, "class_weight_frozen.csv"), index=False)

# ---- 4) days after a price spike ----
t = build_table(df)
t = t[t.day >= pd.Timestamp("2015-01-01")]
day_feat = t.groupby("day")[["skew_prev", "share_above_prev"]].first()
spike_days = day_feat.index[day_feat.share_above_prev < 0.15]   # day D: <15% of half-hours above its mean
P["after_spike"] = P.day.isin(spike_days)
sp = []
for (m, a), g in P[P.model.isin(NAMES)].groupby(["model", "after_spike"]):
    sp.append({"model": m, "after_spike_day": a, "n_days": g.day.nunique(),
               "class1_share": g.c_true.mean() * 100, "acc": acc(g.c_true, g.c_pred),
               "balacc": balacc(g.c_true, g.c_pred)})
SP = pd.DataFrame(sp).round(2)
SP.to_csv(os.path.join(OUT, "post_spike_days.csv"), index=False)

# ---- 5) accuracy vs balanced accuracy ----
AB = (P[P.model == "lgbm"].groupby("year")
      .apply(lambda g: pd.Series({"acc": acc(g.c_true, g.c_pred), "balacc": balacc(g.c_true, g.c_pred),
                                  "class1_share": g.c_true.mean() * 100}), include_groups=False))
AB["acc_minus_balacc"] = AB.acc - AB.balacc
AB.round(2).to_csv(os.path.join(OUT, "acc_vs_balacc_by_year.csv"))

# ---- 6) input shift: key inputs outside the 2010-2014 range ----
tt = build_table(df)
tt["year"] = tt.day.dt.year
keys = ["neg_share_prev", "skew_prev", "level_vs_typical", "z_lag1", "demand_rel_lag1"]
S = tt.groupby("year")[keys].agg(["mean", "std"])
S.round(3).to_csv(os.path.join(OUT, "input_shift_by_year.csv"))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
neg = tt.groupby("year")["neg_share_prev"].mean() * 100
axes[0].bar(neg.index, neg.values); axes[0].set_ylabel("Half-hours with negative price on day D (%)")
axes[0].set_title("Negative prices (input)")
mid = tt[tt.period.between(22, 27)].groupby("year")["demand_rel_lag1"].mean()
axes[1].plot(mid.index, mid.values, marker="o"); axes[1].set_ylabel("Midday demand / daily mean")
axes[1].set_title("Midday demand dip (rooftop solar)")
sk = tt.groupby("year")["skew_prev"].std()
axes[2].plot(sk.index, sk.values, marker="o"); axes[2].set_ylabel("Std of skew_prev")
axes[2].set_title("Spikiness of day D prices")
from matplotlib.ticker import MaxNLocator
for a in axes:
    a.set_xlabel("Year"); a.axvspan(2009.5, 2014.5, color="grey", alpha=0.15, label="training years")
    a.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].legend(loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "input_shift_by_year.png"), dpi=150)

pd.set_option("display.width", 160)
print("Recall by year:\n", R.round(1).to_string(index=False))
print(f"\nMonthly: corr(class1 share, gain) = {r_gain:.2f}; corr(class1 share, lgbm balacc) = {r_lgbm:.2f}")
print(f"Months where LightGBM loses to baseline: {(M.gain < 0).sum()} of {len(M)}")
print("\nclass_weight on frozen models (2015-2026):\n", CW.to_string(index=False))
print(f"\nDays after a spike day: {len(spike_days)} of {day_feat.shape[0]}")
print(SP.to_string(index=False))
print("\nAccuracy vs balanced accuracy (lgbm):\n", AB.round(2).to_string())
print("\nNegative-price share of day D by year (%):\n", neg.round(2).to_string())
print("\nMidday demand / daily mean by year:\n", mid.round(3).to_string())

# ---- 7) has the daily shape of the target changed? class-1 share by half-hour, by era ----
tt["era"] = pd.cut(tt.year, [2009, 2014, 2019, 2022, 2026],
                   labels=["2010-2014 (training)", "2015-2019", "2020-2022", "2023-2026"])
shape = (tt.dropna(subset=["y_up"]).groupby(["era", "period"], observed=True)["y_up"].mean() * 100).unstack("era")
shape.round(1).to_csv(os.path.join(OUT, "class1_share_by_period_era.csv"))
fig, ax = plt.subplots(figsize=(9, 3.8))
for era in shape.columns:
    ax.plot((shape.index + 1) / 2, shape[era], marker=".", label=era)
ax.set_xlabel("Hour of day (end of half-hour, AEST)"); ax.set_ylabel("Class 1 share (%)")
ax.set_title("How often each half-hour is priced above the previous day's mean")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(OUT, "class1_share_by_period_era.png"), dpi=150)
print("\nClass-1 share by half-hour (selected hours):")
print(shape.loc[[3, 7, 13, 23, 25, 35, 37]].round(1).rename(index=lambda p: f"{(p + 1) / 2:.1f}h").to_string())

# ---- 8) why the frozen logistic regression degrades: per-feature change in its logit ----
# Average contribution of each (standardised / one-hot) input to the frozen LogReg logit,
# 2025 minus 2014, using the scaler and coefficients fitted on 2010-2014. Report: Section VI-A.
lr = fit(df.loc[:"2015-01-01 00:00"], "logreg")
pre, clf = lr.steps[0][1], lr.steps[1][1]
names = pre.get_feature_names_out()
tl = build_table(df)
tl = tl.dropna(subset=["y_up"] + list(lr.feature_cols_))
tl["year"] = tl.day.dt.year


def mean_contrib(rows):
    X = pre.transform(rows[lr.feature_cols_])
    X = X.toarray() if hasattr(X, "toarray") else X
    return pd.Series((X * clf.coef_[0]).mean(axis=0), index=names)


delta = (mean_contrib(tl[tl.year == 2025]) - mean_contrib(tl[tl.year == 2014])).sort_values()
num_cols = list(pre.transformers_[0][2])
scaler = pre.named_transformers_["num"]
k = num_cols.index("neg_share_prev")
z = lambda yr: ((tl.loc[tl.year == yr, "neg_share_prev"] - scaler.mean_[k]) / scaler.scale_[k]).mean()
L = pd.DataFrame({"feature": delta.index, "logit_change_2025_vs_2014": delta.values})
L.round(4).to_csv(os.path.join(OUT, "logreg_logit_shift_2025_vs_2014.csv"), index=False)
print(f"\nneg_share_prev standardised mean: 2014 = {z(2014):.2f}, 2025 = {z(2025):.2f}")
print(f"Change in mean LogReg logit 2014 -> 2025: total {delta.sum():.2f}; "
      f"neg_share_prev alone {delta['num__neg_share_prev']:.2f}")
