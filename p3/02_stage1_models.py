"""P3 step 2: Stage 1 model selection for price direction, then frozen evaluation.
Usage: python 02_stage1_models.py path/to/nem_weather_halfhourly_2010_2026.csv

Stage 1: train on target days in 2010-2013, select hyper-parameters on 2014 (balanced accuracy).
Then refit the chosen settings on 2010-2014 = frozen models, and score them on 2015-2026
without any update (input for P5's monthly CI / drift work).

Outputs (p3/outputs/):
  stage1_grid.csv            every setting tried, with 2014 accuracy / balanced accuracy
  stage1_validation.csv      best setting per model vs both baselines on 2014
  frozen_by_year.csv/.png    frozen models vs baselines, 2015-2026
  feature_importance.png     LightGBM gain importance (frozen model)
  price_predictions_frozen.parquet   timestamp, model, c_true, c_pred, c_prob
"""
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from price_features import build_table, feature_names
from p3_models import fit_model, predict_proba_up

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


def balanced_accuracy(y, yhat):
    y, yhat = np.asarray(y, int), np.asarray(yhat, int)
    rec = [np.mean(yhat[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(rec) * 100)


def accuracy(y, yhat):
    return float(np.mean(np.asarray(y, int) == np.asarray(yhat, int)) * 100)


df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"], index_col="timestamp").sort_index()
t = build_table(df)
cols = feature_names(t)
t = t.dropna(subset=["y_up"] + cols)
t["year"] = t["day"].dt.year
train, valid = t[t.year <= 2013], t[t.year == 2014]
print(f"{len(cols)} features; train {len(train)} rows, valid {len(valid)} rows")

# ---------------- hyper-parameter grid, chosen on 2014 ----------------
grids = {
    "logreg": [{"C": C, "class_weight": cw}
               for C, cw in itertools.product([0.01, 0.1, 1.0], [None, "balanced"])],
    "lgbm": [{"n_estimators": n, "num_leaves": nl, "learning_rate": 0.03,
              "min_child_samples": 200, "class_weight": cw}
             for n, nl, cw in itertools.product([200, 500, 1000], [15, 31, 63], [None, "balanced"])],
}
rows, best = [], {}
for name, grid in grids.items():
    for p in grid:
        m = fit_model(name, train, p)
        pred = (predict_proba_up(m, valid) >= 0.5).astype(int)
        r = {"model": name, **p, "val_acc": accuracy(valid.y_up, pred),
             "val_balacc": balanced_accuracy(valid.y_up, pred)}
        rows.append(r)
        print(r)
        if name not in best or r["val_balacc"] > best[name][1]:
            best[name] = (p, r["val_balacc"])
grid_df = pd.DataFrame(rows)
grid_df.to_csv(os.path.join(OUT, "stage1_grid.csv"), index=False)

val_rows = [
    {"model": "baseline_yesterday", "val_acc": accuracy(valid.y_up, valid.up_lag1),
     "val_balacc": balanced_accuracy(valid.y_up, valid.up_lag1)},
    {"model": "baseline_lastweek", "val_acc": accuracy(valid.y_up, valid.up_lag7),
     "val_balacc": balanced_accuracy(valid.y_up, valid.up_lag7)},
]
for name, (p, _) in best.items():
    r = grid_df[(grid_df.model == name)].sort_values("val_balacc").iloc[-1]
    val_rows.append({"model": name, "params": str(p), "val_acc": r.val_acc, "val_balacc": r.val_balacc})
val_df = pd.DataFrame(val_rows).round(2)
val_df.to_csv(os.path.join(OUT, "stage1_validation.csv"), index=False)
print("\nStage 1 validation (2014):\n", val_df.to_string(index=False))

# ---------------- frozen models: refit on 2010-2014, score 2015-2026 ----------------
fit_rows = t[t.year <= 2014]
test = t[t.year >= 2015]
preds = []
frozen = {}
for name, (p, _) in best.items():
    m = fit_model(name, fit_rows, p)
    frozen[name] = m
    prob = predict_proba_up(m, test)
    preds.append(pd.DataFrame({"timestamp": test.index, "model": name,
                               "c_true": test.y_up.astype(int).to_numpy(),
                               "c_pred": (prob >= 0.5).astype(int), "c_prob": prob}))
for name, col in (("baseline_yesterday", "up_lag1"), ("baseline_lastweek", "up_lag7")):
    preds.append(pd.DataFrame({"timestamp": test.index, "model": name,
                               "c_true": test.y_up.astype(int).to_numpy(),
                               "c_pred": test[col].astype(int).to_numpy(), "c_prob": np.nan}))
P = pd.concat(preds, ignore_index=True)
P.to_parquet(os.path.join(OUT, "price_predictions_frozen.parquet"), index=False)

P["year"] = pd.to_datetime(P.timestamp - pd.Timedelta("30min")).dt.year
yearly = P.groupby(["model", "year"]).apply(
    lambda g: pd.Series({"acc": accuracy(g.c_true, g.c_pred), "balacc": balanced_accuracy(g.c_true, g.c_pred)}),
    include_groups=False).unstack("model")
yearly.round(1).to_csv(os.path.join(OUT, "frozen_by_year.csv"))
print("\nFrozen models by year (balanced accuracy %):\n", yearly["balacc"].round(1).to_string())
overall = P.groupby("model").apply(lambda g: balanced_accuracy(g.c_true, g.c_pred), include_groups=False)
print("\n2015-2026 overall balanced accuracy:\n", overall.round(2).to_string())

fig, ax = plt.subplots(figsize=(9, 4))
labels = {"lgbm": "LightGBM (frozen)", "logreg": "Logistic Regression (frozen)",
          "baseline_yesterday": "Baseline: yesterday", "baseline_lastweek": "Baseline: last week"}
for k, lab in labels.items():
    ax.plot(yearly.index, yearly["balacc"][k], marker="o", label=lab,
            ls="--" if k.startswith("baseline") else "-")
ax.set_xlabel("Year"); ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("Price direction: frozen models (trained 2010-2014) vs baselines")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "frozen_by_year.png"), dpi=150)

# ---------------- feature importance (LightGBM, gain) ----------------
lg = frozen["lgbm"]
imp = pd.Series(lg.booster_.feature_importance("gain"), index=lg.feature_cols_)
imp = (imp / imp.sum() * 100).sort_values()
fig, ax = plt.subplots(figsize=(7, 8))
imp.tail(20).plot.barh(ax=ax)
ax.set_xlabel("Share of total gain (%)"); ax.set_title("LightGBM feature importance (top 20)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150)
print("\nTop 10 features:\n", imp.tail(10)[::-1].round(1).to_string())
