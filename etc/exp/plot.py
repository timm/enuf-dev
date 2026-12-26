#!/usr/bin/env python3
"""plot.py: per-data-set AUC, one line per learner, sets sorted by
`enuf forest`. Same data as tex.py. Usage: python3 etc/exp/plot.py"""
import os, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tex                                   # reuse its loading, do not copy it

KEY = "TabICL"      # sort by the strongest arm
short = lambda k: (k.replace("rules, best bin per attribute, plus pairs of the top 6",
                             "rules + pairs of top 6")
                    .replace("rules, best bin, ", "rules: ")
                    .replace(" attributes", " attrs").replace(" attribute", " attr"))
order = sorted(range(len(tex.both)), key=lambda i: tex.V[KEY][i])
sets = [tex.both[i] for i in order]

STYLE = {                                    # colour, width, z
 "TabICL":                    ("#111111", 1.8, 5),
 "LightGBM":                  ("#2563a8", 1.6, 4),
 "enuf forest":                       ("#b03a48", 2.4, 6),
 "rules, best bin per attribute, plus pairs of the top 6": ("#8a5a00", 2.0, 4),
 "rules, best bin, all attributes":   ("#0b7d60", 1.3, 3),
 "rules, best bin, top 4 attributes": ("#6fb89b", 1.4, 2)}

F = 1.55                                 # 13in art lands at 7.17in on an
plt.rcParams.update({                     # IEEEtran page: pre-scale the type
  "font.size":        10 * F,
  "axes.titlesize":   11 * F,
  "axes.labelsize":   10 * F,
  "xtick.labelsize":   9 * F,
  "ytick.labelsize":   9 * F,
  "legend.fontsize":   9 * F,
  "legend.title_fontsize": 9 * F})
fig, ax = plt.subplots(figsize=(13, 3.45))
for k, v in tex.V.items():
  c, lw, z = STYLE.get(k, ("#888", 1, 1))
  ax.plot(range(len(sets)), [v[i] for i in order], color=c, lw=lw, zorder=z,
          label=f"{short(k)}  {st.mean(v):.0f}$\\pm${st.stdev(v):.0f}")
ax.set_xlim(-1, len(sets)); ax.set_ylim(0, 103)
ax.set_xlabel(f"classification: {len(sets)} data sets, sorted by "
              f"{KEY};  legend shows mean $\\pm$ sd")
ax.set_ylabel("AUC")
ax.text(len(sets) - 1, 51, "chance", fontsize=8 * F, color="#555",
        ha="right", va="bottom")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="center right", bbox_to_anchor=(.997, .5), ncol=1,
          bbox_transform=fig.transFigure,   # beside the plot, not over it
          frameon=False, handlelength=1.5, labelspacing=.6,
          borderaxespad=0)


ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
ax.yaxis.set_minor_locator(FixedLocator(list(range(10, 100, 10))))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.tick_params(axis="y", which="minor", length=0)
ax.grid(axis="y", which="both", color="#000", alpha=.22, ls=(0, (4, 3)), lw=.7)

fig.tight_layout(rect=(0, 0, .79, 1))    # leave the right strip free
out = os.path.expanduser("~/gh/enuf-dev/docs/rules_auc")
fig.savefig(out + ".png", dpi=200)
fig.savefig(out + ".pdf")
print("wrote", out + ".png", "and .pdf;", len(sets), "data sets")
