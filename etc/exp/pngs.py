import sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, SUB, BLUE, TINT, GRID = "#191919", "#666666", "#257de0", "#bcd8f6", "#e6e6e6"
def chart(rows, title, out):
  fig, ax = plt.subplots(figsize=(8, .5 * len(rows) + 1.3), dpi=200)
  for i, (name, lo, med, hi) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([lo, hi], [y, y], color=TINT, lw=7, solid_capstyle="round", zorder=2)
    ax.plot([med], [y], "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=3)
    ax.text(49, y, name, ha="right", va="center", color=INK, fontsize=10.5)
    ax.text(102, y, f"{lo} / {med} / {hi}", ha="left", va="center", color=INK, fontsize=10)
  ax.set_xlim(50, 100); ax.set_ylim(-.7, len(rows) - .3)
  ax.set_xticks(range(50, 101, 10)); ax.set_yticks([])
  ax.tick_params(axis="x", colors=SUB, labelsize=9, length=0)
  ax.grid(axis="x", color=GRID, lw=.8, zorder=0); ax.set_axisbelow(True)
  for s in ax.spines.values(): s.set_visible(False)
  ax.set_xlabel("AUC, percent. Bar: 25th to 75th percentile of 104 data sets."
                " Dot: median.", color=SUB, fontsize=9, labelpad=8)
  ax.text(102, len(rows) - .35, "q25 / med / q75", color=SUB, fontsize=8.5,
          ha="left", va="bottom")
  fig.suptitle(title, x=.02, ha="left", color=INK, fontsize=12.5,
               fontweight="bold")
  fig.subplots_adjust(left=.36, right=.84, top=.84, bottom=.2)
  fig.savefig(out, facecolor="white"); print(out)
d = sys.argv[1]
chart([("rules, best bin, all attributes", 72, 82, 91),
       ("rules, best bin, top 8 attributes", 71, 82, 91),
       ("rules, best bin, top 4 attributes", 69, 80, 89),
       ("rules, best bin, top 2 attributes", 67, 76, 85),
       ("rules, best bin, top 1 attribute", 63, 70, 79)],
      "Shorter rules: free down to 8 attributes, then costly", d + "/rules1.png")
chart([("TabICL (cache)", 86, 97, 100), ("LightGBM (cache)", 80, 93, 99),
       ("enuf forest", 75, 87, 97),
       ("rules, best bin, top 8 attributes", 71, 82, 91)],
      "Readable rules sit 5 AUC points under the enuf forest", d + "/rules2.png")
