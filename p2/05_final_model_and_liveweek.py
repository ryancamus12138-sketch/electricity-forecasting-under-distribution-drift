"""P2 step 5: final demand model settings and the live-week forecast (7-13 Dec 2026).
Usage: python 05_final_model_and_liveweek.py path/to/nem_weather_halfhourly_2010_2026.csv   (~5 min)
Needs outputs/window_choice.csv from step 3 (the best LightGBM window is used).

The final model is trained up to 31 Oct 2026 and scored on 7-13 Dec 2026, about 5 weeks after
its last training day. We mimic this with a rolling origin over 2023-01 .. 2026-10: for every
test month, the chosen configuration is trained on data ending 5 weeks before the month starts,
then scored week by week (Monday-Sunday). The spread of weekly MAPE and of the weekly relative
improvement I = 100 (1 - MAPE_model / MAPE_baseline) gives the interval for one week.

Outputs (p2/outputs/):
  final_config.json        window and hyper-parameters of the final demand model (for P1's package)
  liveweek_weekly.csv      one row per test week: model / baseline MAPE, I
  liveweek_forecast.csv    summary: median and 95% range (all weeks, and Nov-Jan weeks), mark bands
  liveweek_I_hist.png      distribution of weekly I with the live-mark bands
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p2_api import fit, load_csv, predict
from p2_models import DEFAULT_PARAMS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
LOOK = pd.Timedelta(days=10)
GAP = pd.Timedelta(weeks=5)
YEARS_OF = {"1 year": 1, "2 years": 2, "3 years": 3, "5 years": 5}

wc = pd.read_csv(os.path.join(OUT, "window_choice.csv"))
best = wc[(wc.model == "lgbm") & wc.window.isin(YEARS_OF)].sort_values("mape").iloc[0]
YEARS = YEARS_OF[best.window]
print(f"Chosen window (step 3): last {YEARS} year(s), LightGBM {DEFAULT_PARAMS['lgbm']}")


def train(df, end):
    end = pd.Timestamp(end)
    start = end - pd.DateOffset(years=YEARS) + pd.Timedelta(days=1)
    return fit(df.loc[start - LOOK: end + pd.Timedelta(days=1)], "lgbm", train_start=start)


def mape(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) / np.asarray(y)) * 100)


def band(i):
    return 5 if i >= 40 else 4 if i >= 30 else 3 if i >= 20 else 2 if i >= 10 else 1 if i > 0 else 0


df = load_csv(sys.argv[1])
rows = []
for month in pd.date_range("2023-01-01", "2026-10-01", freq="MS"):
    m = train(df, month - GAP - pd.Timedelta(days=1))
    out = predict(m, df, month, month + pd.offsets.MonthEnd(0))
    out["day"] = (out.timestamp - pd.Timedelta("30min")).dt.normalize()
    out["base"] = df["nsw_demand"].reindex(out.timestamp - pd.Timedelta(days=1)).to_numpy()
    out["week"] = out.day - pd.to_timedelta(out.day.dt.day_of_week, unit="D")
    for wk, g in out.groupby("week"):
        if g.day.nunique() < 7:          # whole Monday-Sunday weeks only (like the live week)
            continue
        mm, mb = mape(g.y_true, g.y_pred), mape(g.y_true, g.base)
        rows.append({"week": wk.date(), "train_end": (month - GAP - pd.Timedelta(days=1)).date(),
                     "mape_model": mm, "mape_baseline": mb, "I": 100 * (1 - mm / mb)})
    print(month.date(), f"{rows[-1]['mape_model']:.2f}" if rows else "")

wk = pd.DataFrame(rows)
wk["mark"] = wk.I.apply(band)
wk.round(3).to_csv(os.path.join(OUT, "liveweek_weekly.csv"), index=False)
summer = wk[pd.to_datetime(wk.week).dt.month.isin([11, 12, 1])]


def summ(d, label):
    q = lambda s, p: float(np.percentile(s, p))
    return {"weeks": label, "n": len(d),
            "mape_median": q(d.mape_model, 50), "mape_2.5%": q(d.mape_model, 2.5), "mape_97.5%": q(d.mape_model, 97.5),
            "I_median": q(d.I, 50), "I_2.5%": q(d.I, 2.5), "I_97.5%": q(d.I, 97.5),
            "share_I>=40 (5 marks)": float((d.I >= 40).mean() * 100),
            "share_I<=0 (0 marks)": float((d.I <= 0).mean() * 100),
            "expected_mark": float(d.mark.mean())}


fc = pd.DataFrame([summ(wk, "all weeks 2023-2026"), summ(summer, "Nov-Jan weeks")]).round(2)
fc.to_csv(os.path.join(OUT, "liveweek_forecast.csv"), index=False)
print("\nLive-week forecast (one week, model trained ~5 weeks earlier):\n", fc.T.to_string())
print("\nMark distribution (all weeks):\n", wk.mark.value_counts().sort_index().to_string())

with open(os.path.join(OUT, "final_config.json"), "w") as fh:
    json.dump({"model": "lgbm", "window_years": YEARS, "train_until": "2026-10-31",
               "params": DEFAULT_PARAMS["lgbm"], "seed": 0,
               "how": "p2_api.fit(df.loc[start - 10 days:], 'lgbm', train_start=start) with "
                      "start = 2026-10-31 - window_years + 1 day; predict with p2_api.predict_day"},
              fh, indent=2)

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(wk.I, bins=30, color="C0", alpha=0.8)
for x, lab in ((0, "0"), (10, "2"), (20, "3"), (30, "4"), (40, "5 marks")):
    ax.axvline(x, color="k", ls=":", lw=0.8); ax.text(x + 0.5, ax.get_ylim()[1] * 0.92, lab, fontsize=8)
ax.set_xlabel("Weekly improvement over baseline, I (%)"); ax.set_ylabel("Number of weeks")
ax.set_title(f"Rolling-origin weekly I, 2023-2026 (LightGBM, last {YEARS} years, 5-week gap)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "liveweek_I_hist.png"), dpi=150)
