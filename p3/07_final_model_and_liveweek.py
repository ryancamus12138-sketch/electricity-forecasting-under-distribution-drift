"""P3 step 7: Stage 3 choice of the final training window, and the live-week forecast for price.
Usage: python 07_final_model_and_liveweek.py path/to/csv           (~4 min)

A) Window choice on a held-out recent period (as the spec suggests): every candidate is trained
   on data up to 2025-06-30 and scored on 2025-07-01 .. 2026-10-31.
B) Live-week forecast: the final model is trained up to 31 Oct 2026 and scored on 7-13 Dec 2026,
   i.e. about 5 weeks after its last training day. We mimic this with a rolling origin over
   2023-2026: for every test month, the chosen configuration is trained on data ending ~5 weeks
   before the month starts, then scored week by week (Monday-Sunday). The spread of weekly
   balanced accuracy and of the weekly gain over the baseline gives the interval for one week.

Outputs (p3/outputs/):
  window_choice.csv / .png        candidates on the held-out period
  liveweek_weekly.csv             one row per test week: model / baseline balanced acc., gain
  liveweek_forecast.csv           summary: median and 95% range, December weeks, mark bands
  liveweek_gain_hist.png          distribution of weekly gain, with the live-mark bands
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p3_api import fit, load_csv, predict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
LOOK = pd.Timedelta(days=10)


def balacc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return np.mean([np.mean(p[y == c] == c) for c in (0, 1) if np.any(y == c)]) * 100


def train(df, end, years, name="lgbm", halflife=None):
    """Train on the `years` years ending on day `end` (None = all data)."""
    end = pd.Timestamp(end)
    upto = df.loc[: end + pd.Timedelta(days=1)]               # includes the (end+1) 00:00 interval
    if years is None:
        return fit(upto, name, halflife_days=halflife)
    start = end - pd.DateOffset(years=years) + pd.Timedelta(days=1)
    return fit(upto.loc[start - LOOK:], name, train_start=start, halflife_days=halflife)


df = load_csv(sys.argv[1])

# ---------------- A) window choice ----------------
END_A, TEST_A = "2025-06-30", ("2025-07-01", "2026-10-31")
cands = [("1 year", 1, None), ("2 years", 2, None), ("3 years", 3, None), ("5 years", 5, None),
         ("all data (2010-)", None, None), ("all data, half-life 1 year", None, 365),
         ("all data, half-life 2 years", None, 730)]
rows = []
base = None
for name in ("lgbm", "logreg"):
    for label, yrs, hl in cands:
        out = predict(train(df, END_A, yrs, name, hl), df, *TEST_A)
        if base is None:
            from price_features import build_table
            tb = build_table(df.loc[pd.Timestamp(TEST_A[0]) - LOOK:])
            tb = tb[tb.day >= pd.Timestamp(TEST_A[0])]
            base = balacc(tb.y_up, tb.up_lag1)
        b = balacc(out.c_true, out.c_pred)
        rows.append({"model": name, "window": label, "balacc": b, "gain_vs_baseline": b - base})
        print(rows[-1])
A = pd.DataFrame(rows).round(2)
A.to_csv(os.path.join(OUT, "window_choice.csv"), index=False)
best = A[A.model == "lgbm"].sort_values("balacc").iloc[-1]
best_cfg = next(c for c in cands if c[0] == best.window)
print(f"\nBaseline (yesterday) on held-out period: {base:.2f}%")
print(f"Chosen final configuration: LightGBM, {best.window}")

fig, ax = plt.subplots(figsize=(9, 4))
w = 0.38
x = np.arange(len(cands))
for i, (name, lab) in enumerate((("lgbm", "LightGBM"), ("logreg", "Logistic Regression"))):
    ax.bar(x + (i - 0.5) * w, A[A.model == name].balacc, w, label=lab)
ax.axhline(base, c="k", ls="--", lw=1, label="Baseline: yesterday")
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cands], rotation=20, ha="right", fontsize=8)
ax.set_ylim(base - 5, A.balacc.max() + 3.5)
ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("Training window, scored on Jul 2025 - Oct 2026 (trained up to 30 Jun 2025)")
ax.legend(fontsize=8, loc="upper center", ncol=3); fig.tight_layout(); fig.savefig(os.path.join(OUT, "window_choice.png"), dpi=150)

# ---------------- B) rolling-origin weekly evaluation ----------------
_, yrs, hl = best_cfg
weekly = []
months = pd.date_range("2023-01-01", "2026-10-01", freq="MS")
for m0 in months:
    m1 = m0 + pd.offsets.MonthEnd(0)
    train_end = m0 - pd.Timedelta(days=36)                 # ~5 weeks before the month starts
    model = train(df, train_end, yrs, "lgbm", hl)
    out = predict(model, df, m0, m1)
    out["day"] = (out.timestamp - pd.Timedelta("30min")).dt.normalize()
    tb = build_table(df.loc[m0 - LOOK: m1 + pd.Timedelta(days=1)])
    tb = tb[(tb.day >= m0) & (tb.day <= m1)]
    out["base_pred"] = tb.up_lag1.astype(int).to_numpy()
    out["week"] = out.day - pd.to_timedelta(out.day.dt.day_of_week, unit="D")
    for wk, g in out.groupby("week"):
        if g.day.nunique() < 7:                            # keep whole Mon-Sun weeks only
            continue
        weekly.append({"week": wk.date(), "train_end": train_end.date(),
                       "balacc": balacc(g.c_true, g.c_pred), "base_balacc": balacc(g.c_true, g.base_pred),
                       "class1_share": g.c_true.mean() * 100})
W = pd.DataFrame(weekly)
W["gain"] = W.balacc - W.base_balacc
W.round(2).to_csv(os.path.join(OUT, "liveweek_weekly.csv"), index=False)


def band(g):
    return 5 if g >= 8 else 4 if g >= 6 else 3 if g >= 4 else 2 if g >= 2 else 1 if g > 0 else 0


def summary(D, label):
    q = lambda s: np.percentile(s, [2.5, 50, 97.5])
    ba, gn = q(D.balacc), q(D.gain)
    marks = D.gain.apply(band)
    return {"weeks": label, "n_weeks": len(D),
            "balacc_median": ba[1], "balacc_2.5%": ba[0], "balacc_97.5%": ba[2],
            "gain_median": gn[1], "gain_2.5%": gn[0], "gain_97.5%": gn[2],
            "P(gain>0)": (D.gain > 0).mean() * 100,
            **{f"P(mark={k})": (marks == k).mean() * 100 for k in range(5, -1, -1)},
            "expected_mark": marks.mean()}


dec = W[pd.to_datetime(W.week).dt.month.isin([11, 12]) | (pd.to_datetime(W.week).dt.month == 1)]
summer = W[pd.to_datetime(W.week).dt.month.isin([12, 1, 2])]
S = pd.DataFrame([summary(W, "all weeks 2023-2026"), summary(W[pd.to_datetime(W.week) >= pd.Timestamp("2025-01-01")], "weeks 2025-2026"),
                  summary(dec, "Nov-Jan weeks"), summary(summer, "summer weeks (Dec-Feb)")]).round(2)
S.to_csv(os.path.join(OUT, "liveweek_forecast.csv"), index=False)
pd.set_option("display.width", 200)
print("\nWindow choice:\n", A.to_string(index=False))
print("\nLive-week forecast (one week, model trained ~5 weeks earlier):\n", S.T.to_string())

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(W.gain, bins=30, color="#2c7fb8", alpha=0.85)
for edge in (0, 2, 4, 6, 8):
    ax.axvline(edge, c="grey", ls=":", lw=1)
ax.axvline(W.gain.median(), c="r", lw=1.5, label=f"median gain {W.gain.median():.1f} pp")
ax.set_xlabel("Weekly gain in balanced accuracy over the baseline (percentage points)")
ax.set_ylabel("Number of weeks")
ax.set_title(f"Rolling-origin weekly gains, 2023-2026 ({len(W)} weeks); dotted lines = mark bands")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "liveweek_gain_hist.png"), dpi=150)
