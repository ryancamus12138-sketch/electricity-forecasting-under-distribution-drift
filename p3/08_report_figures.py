"""P3 step 8: figures sized for ONE column of the two-column report (about 8.6 cm wide).
Usage: python 08_report_figures.py          (needs outputs/ from steps 02, 05 and 07)

Writes outputs/report/ as PNG (300 dpi) and PDF (vector, preferred in Overleaf):
  p3_frozen_by_year        frozen models vs both baselines, balanced accuracy by year
  p3_class1_by_period      class-1 share by half-hour of day, training era vs later eras
  p3_liveweek_gain         weekly gain over the baseline (rolling origin), with mark bands
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
REP = os.path.join(OUT, "report")
os.makedirs(REP, exist_ok=True)

COL_W = 3.35   # inches: one column of the report (~8.6 cm)
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.1, "lines.markersize": 3})


def save(fig, name, h_pad=None):
    fig.tight_layout(pad=0.3, h_pad=h_pad)
    fig.savefig(os.path.join(REP, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(REP, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# 1) frozen models vs baselines by year
y = pd.read_csv(os.path.join(OUT, "frozen_by_year.csv"), header=[0, 1], index_col=0)["balacc"]
y.index = y.index.astype(int)
fig, ax = plt.subplots(figsize=(COL_W, 2.45))
for col, lab, ls in (("lgbm", "LightGBM", "-"), ("logreg", "Logistic Regression", "-"),
                     ("baseline_yesterday", "Baseline: yesterday", "--"),
                     ("baseline_lastweek", "Baseline: last week", ":")):
    ax.plot(y.index, y[col], ls=ls, marker="o", label=lab)
ax.set_xlabel("Year"); ax.set_ylabel("Balanced accuracy (%)")
ax.set_xticks(y.index[::2])
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.set_ylim(66, 82.5)
ax.grid(alpha=0.25)
save(fig, "p3_frozen_by_year")

# 2) class-1 share by half-hour, by era
s = pd.read_csv(os.path.join(OUT, "class1_share_by_period_era.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(COL_W, 2.2))
for era in s.columns:
    ax.plot((s.index + 1) / 2, s[era], label=era, lw=1.4 if "training" in era else 1.0)
ax.set_xlabel("Hour of day (end of half-hour, AEST)")
ax.set_ylabel("Class 1 share (%)")
ax.set_xticks(range(0, 25, 4)); ax.set_xlim(0, 24); ax.set_ylim(0, 100)
ax.legend(loc="upper left", frameon=False)
ax.grid(alpha=0.25)
save(fig, "p3_class1_by_period")

# 3) weekly gain distribution for the live-week forecast
w = pd.read_csv(os.path.join(OUT, "liveweek_weekly.csv"))
fig, ax = plt.subplots(figsize=(COL_W, 2.0))
ax.hist(w["gain"], bins=25, color="#2c7fb8", alpha=0.85)
for edge in (0, 2, 4, 6, 8):
    ax.axvline(edge, c="grey", ls=":", lw=0.8)
ax.axvline(w["gain"].median(), c="r", lw=1.2, label=f"Median {w['gain'].median():.1f} pp")
ax.set_xlabel("Weekly gain in balanced accuracy over baseline (pp)")
ax.set_ylabel("Number of weeks")
ax.legend(frameon=False)
save(fig, "p3_liveweek_gain")
print("Saved to", REP)


# 4) combined figure for the report: (a) frozen BA by year, (b) class-1 share by hour and era
fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 4.05), gridspec_kw={"height_ratios": [1, 1]})
for col, lab, ls in (("lgbm", "LightGBM", "-"), ("logreg", "Logistic Regression", "-"),
                     ("baseline_yesterday", "Baseline: yesterday", "--"),
                     ("baseline_lastweek", "Baseline: last week", ":")):
    a1.plot(y.index, y[col], ls=ls, marker="o", label=lab)
a1.set_xlabel("Year", labelpad=1); a1.set_ylabel("Balanced acc. (%)")
a1.set_xticks(y.index[::2]); a1.set_ylim(66, 82.5); a1.grid(alpha=0.25)
a1.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
          handlelength=2.2, columnspacing=1.0)
a1.text(-0.16, 1.02, "(a)", transform=a1.transAxes, fontweight="bold", va="bottom")
short = {"2010-2014 (training)": "2010–14 (train)", "2015-2019": "2015–19",
         "2020-2022": "2020–22", "2023-2026": "2023–26"}
for era in s.columns:
    a2.plot((s.index + 1) / 2, s[era], label=short.get(era, era), lw=1.4 if "training" in era else 1.0)
a2.set_xlabel("Hour of day (end of half-hour, AEST)", labelpad=1); a2.set_ylabel("Class 1 share (%)")
a2.set_xticks(range(0, 25, 4)); a2.set_xlim(0, 24); a2.set_ylim(0, 100); a2.grid(alpha=0.25)
a2.legend(loc="upper left", frameon=False, ncol=2, columnspacing=1.0)
a2.text(-0.16, 1.02, "(b)", transform=a2.transAxes, fontweight="bold", va="bottom")
save(fig, "p3_degradation_combined", h_pad=1.6)
print("Saved combined figure")
