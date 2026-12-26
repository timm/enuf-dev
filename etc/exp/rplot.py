#!/usr/bin/env python3
"""rplot.py: per-data-set regression score, one line per learner, sets
sorted by `enuf forest`. Same data as rtex.py, which it imports so the
table and the chart cannot disagree.  Usage: python3 etc/exp/rplot.py"""
import os, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rtex                                 # reuse its loading, do not copy it

KEY = "TabICL"      # sort by the strongest arm
SHOW = ["TabICL", "enuf forest",              # legend in rank order
        "groups, then points per bin, top 8 attributes", "LightGBM"]
STYLE = {"TabICL":                         ("#111111", 1.8),
         "LightGBM":                       ("#2563a8", 1.6),
         "enuf forest":                            ("#b03a48", 2.4),
         "groups, then points per bin, top 8 attributes":("#8a5a00", 2.0),
         "rules: points per bin, top 8 attributes":("#0b7d60", 1.3),
         "rules: points per bin, top 4 attributes":("#6fb89b", 1.4)}
short = lambda k: (k
                    .replace("groups, then points per bin, ", "groups + rules: ")
                    .replace("rules: points per bin, ", "rules: ")
                    .replace(" attributes", " attrs").replace(" attribute", " attr")
                    )

order = sorted(range(len(rtex.files)), key=lambda i: rtex.V[KEY][i])

F = 1.55                                  # 13in art lands at 7.17in on an
plt.rcParams.update({                     # IEEEtran page: pre-scale the type
  "font.size": 10 * F, "axes.titlesize": 11 * F, "axes.labelsize": 10 * F,
  "xtick.labelsize": 9 * F, "ytick.labelsize": 9 * F,
  "legend.fontsize": 9 * F, "legend.title_fontsize": 9 * F})
fig, ax = plt.subplots(figsize=(13, 3.45))
for k in SHOW:
  v = rtex.V[k]; c, lw = STYLE[k]
  ax.plot(range(len(order)), [v[i] for i in order], color=c, lw=lw,
          label=f"{short(k)}  {st.mean(v):.0f}$\\pm${st.stdev(v):.0f}")
ax.set_xlim(-1, len(order))
ax.set_ylim(-40, 100)
ax.set_xlabel(f"regression: {len(order)} data sets, sorted by {KEY};"
              f"  legend shows mean $\\pm$ sd")
ax.set_ylabel("score")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="center right", bbox_to_anchor=(.997, .5), ncol=1,
          bbox_transform=fig.transFigure,   # beside the plot, not over it
          frameon=False, handlelength=1.5, labelspacing=.6, borderaxespad=0)
ax.yaxis.set_major_locator(FixedLocator([-40, -20, 0, 20, 40, 60, 80, 100]))
ax.yaxis.set_minor_locator(FixedLocator(list(range(-30, 100, 10))))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.tick_params(axis="y", which="minor", length=0)
ax.grid(axis="y", which="both", color="#000", alpha=.22, ls=(0, (4, 3)), lw=.7)

fig.tight_layout(rect=(0, 0, .79, 1))    # leave the right strip free
out = os.path.expanduser("~/gh/enuf-dev/docs/rules_reg")
fig.savefig(out + ".png", dpi=200)
fig.savefig(out + ".pdf")
print("wrote", out + ".png and .pdf;", len(order), "data sets")
