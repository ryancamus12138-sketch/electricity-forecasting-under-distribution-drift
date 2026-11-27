"""P2 step 2: Stage 1 model selection for demand, frozen evaluation, export for P5.
Usage: python 02_stage1_models.py path/to/nem_weather_halfhourly_2010_2026.csv

Stage 1: train on target days in 2010-2013, select hyper-parameters on 2014 (MAPE).
Then refit the chosen settings on 2010-2014 = frozen models, and score them on
2015-01-01 .. 2026-10-31 without any update.

Outputs (p2/outputs/):
  stage1_grid.csv              every setting tried, with 2014 MAPE / MAE
  best_params.json             chosen hyper-parameters (read by p2_models.py)
  stage1_validation.csv        best setting per model vs both baselines on 2014
  frozen_by_year.csv / .png    frozen models vs baselines, MAPE by year 2015-2026
  feature_importance.png / .csv  LightGBM gain importance (frozen model), share of total gain in %
  p2_frozen_predictions.parquet  team format for P5 (timestamp, model, y_true, y_pred, c_*, split)
"""
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from demand_features import build_table, feature_names
from p2_models import make_model

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


def mape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat) / y) * 100)


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def fit_on(table, name, params):
    m = make_model(name, cols, params)
    m.fit(table[cols], table["y"])
    return m


df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"], index_col="timestamp").sort_index()
t = build_table(df)
cols = feature_names(t)
t = t.dropna(subset=["y"] + cols)
t["year"] = t["day"].dt.year
train, valid = t[t.year <= 2013], t[t.year == 2014]
print(f"{len(cols)} features; train {len(train)} rows, valid {len(valid)} rows")

# ---------------- hyper-parameter grid, chosen on 2014 (MAPE) ----------------
grids = {
    "ridge": [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 1000.0, 3000.0, 10000.0)],
    "lgbm": [{"n_estimators": n, "num_leaves": nl, "learning_rate": 0.05, "min_child_samples": 100}
             for n, nl in itertools.product([300, 600, 1000], [31, 63, 127])],
}
rows, best = [], {}
for name, grid in grids.items():
    for p in grid:
        pred = fit_on(train, name, p).predict(valid[cols])
        r = {"model": name, **p, "val_mape": mape(valid.y, pred), "val_mae": mae(valid.y, pred)}
        rows.append(r)
        print(r)
        if name not in best or r["val_mape"] < best[name][1]:
            best[name] = (p, r["val_mape"])
pd.DataFrame(rows).to_csv(os.path.join(OUT, "stage1_grid.csv"), index=False)
with open(os.path.join(OUT, "best_params.json"), "w") as fh:
    json.dump({k: v[0] for k, v in best.items()}, fh, indent=2)

val_rows = [{"model": "baseline_" + b, "val_mape": mape(valid.y, valid["base_" + b]),
             "val_mae": mae(valid.y, valid["base_" + b])} for b in ("yesterday", "lastweek")]
for name, (p, _) in best.items():
    pred = fit_on(train, name, p).predict(valid[cols])
    val_rows.append({"model": name, "params": str(p),
                     "val_mape": mape(valid.y, pred), "val_mae": mae(valid.y, pred)})
val_df = pd.DataFrame(val_rows).round(3)
val_df.to_csv(os.path.join(OUT, "stage1_validation.csv"), index=False)
print("\nStage 1 validation (2014):\n", val_df.to_string(index=False))

# ---------------- predictions in team format: 2014 valid + frozen 2015-2026 ----------------
fit_rows, test = t[t.year <= 2014], t[(t.year >= 2015) & (t.day <= "2026-10-31")]
parts, frozen = [], {}
for name, (p, _) in best.items():
    m_valid = fit_on(train, name, p)
    frozen[name] = fit_on(fit_rows, name, p)
    for part, m, split in ((valid, m_valid, "valid"), (test, frozen[name], "simulation")):
        parts.append(pd.DataFrame({"timestamp": part.index, "model": name, "y_true": part.y.to_numpy(),
                                   "y_pred": m.predict(part[cols]), "split": split}))
for name, col in (("baseline_yesterday", "base_yesterday"), ("baseline_lastweek", "base_lastweek")):
    for part, split in ((valid, "valid"), (test, "simulation")):
        parts.append(pd.DataFrame({"timestamp": part.index, "model": name, "y_true": part.y.to_numpy(),
                                   "y_pred": part[col].to_numpy(), "split": split}))
P = pd.concat(parts, ignore_index=True)
P["c_true"] = np.nan; P["c_pred"] = np.nan; P["c_prob"] = np.nan
P = P[["timestamp", "model", "y_true", "y_pred", "c_true", "c_pred", "c_prob", "split"]]
P = P.sort_values(["timestamp", "model"]).reset_index(drop=True)
P.to_parquet(os.path.join(OUT, "p2_frozen_predictions.parquet"), index=False)
print("\nrows per split/model:\n", P.groupby(["split", "model"]).size().to_string())

# ---------------- frozen models by year ----------------
S = P[P.split == "simulation"].copy()
S["year"] = (S.timestamp - pd.Timedelta("30min")).dt.year
yearly = S.groupby(["year", "model"]).apply(lambda g: mape(g.y_true, g.y_pred),
                                            include_groups=False).unstack("model")
yearly.round(2).to_csv(os.path.join(OUT, "frozen_by_year.csv"))
print("\nFrozen models by year (MAPE %):\n", yearly.round(2).to_string())
overall = S.groupby("model").apply(lambda g: mape(g.y_true, g.y_pred), include_groups=False)
print("\n2015-2026 overall MAPE:\n", overall.round(2).to_string())

fig, ax = plt.subplots(figsize=(9, 4))
labels = {"lgbm": "LightGBM (frozen)", "ridge": "Ridge (frozen)",
          "baseline_yesterday": "Baseline: yesterday", "baseline_lastweek": "Baseline: last week"}
for k, lab in labels.items():
    ax.plot(yearly.index, yearly[k], marker="o", label=lab, ls="--" if k.startswith("baseline") else "-")
ax.set_xlabel("Year"); ax.set_ylabel("MAPE (%)")
ax.set_title("NSW demand: frozen models (trained 2010-2014) vs baselines")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "frozen_by_year.png"), dpi=150)

# ---------------- feature importance (LightGBM, gain) ----------------
lg = frozen["lgbm"]
imp = pd.Series(lg.booster_.feature_importance("gain"), index=cols)
imp = (imp / imp.sum() * 100).sort_values()
fig, ax = plt.subplots(figsize=(7, 7))
imp.tail(20).plot.barh(ax=ax)
ax.set_xlabel("Share of total gain (%)"); ax.set_title("LightGBM feature importance (top 20)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150)
print("\nTop 10 features:\n", imp.tail(10)[::-1].round(1).to_string())
imp[::-1].round(2).rename("gain_share_pct").to_csv(os.path.join(OUT, "feature_importance.csv"))  # shares quoted in the report
