#!/usr/bin/env -S python3 -B
"""rdr2plot: runs/rdr2knee.pkl -> rdr2-acc.png, rdr2-knee.png
usage: ~/.venvs/plot/bin/python -B rdr2plot.py"""
import pickle, random
from statistics import mean, median, stdev
from rdr2rep import same, ci
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = pickle.load(open("runs/rdr2knee.pkl", "rb"))
INK, DIM, GRID = "#191919", "#666666", "#e4e4e2"
INKS = dict(enuf=("#f47230", "o"), rdr2=("#257de0", "s"), rdr1=("#00b894", "^"))
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
M = lambda s, a: mean(R[s]["R"][a])
def short(s, n=19):
  for x in ("analcatdata_", "-service-center", "-authentication"): s = s.replace(x, "")
  return s[:n]
def rise(s, a="rdr2"): v = list(R[s]["curve"][a].values()); return v[-1] - v[0]
def vs(a, b, ss):
  w = [0, 0, 0]
  for s in ss:
    x, y = R[s]["R"][a], R[s]["R"][b]; w[1 if same(x, y) else 0 if mean(x) > mean(y) else 2] += 1
  return f"{a} v {b} {w} " + ci([M(s, a) - M(s, b) for s in ss])
def tidy(ax):
  ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
  for k in ("top", "right"): ax.spines[k].set_visible(False)

# -- 1. accuracy, every set, equal labels --
fig = plt.figure(figsize=(16, 13.2))
g = fig.add_gridspec(2, 2, width_ratios=[25, 14.5], hspace=.62, wspace=.06, left=.045, right=.99, top=.845, bottom=.135)
A = [fig.add_subplot(g[0, :]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])]
for ax, (lab, a, b) in zip(A, (("2 classes", 2, 2), ("3 to 6 classes", 3, 6), ("7 to 48 classes", 7, 99))):
  x0, X, names = 0, [], []
  for se in (False, True):
    ss = sorted([s for s in R if a <= R[s]["nk"] <= b and R[s]["se"] == se], key=lambda s: -M(s, "enuf"))
    if not ss: continue
    if x0: ax.axvline(x0 + .5, color=DIM, lw=1.2, ls=(0, (5, 4))); x0 += 2
    xs = list(range(x0, x0 + len(ss))); lb = lambda t: None if x0 else t
    for h, (c, mk) in INKS.items():
      m = [M(s, h) for s in ss]; d = [stdev(R[s]["R"][h]) for s in ss]
      ax.fill_between(xs, [max(0, p - q) for p, q in zip(m, d)], [min(100, p + q) for p, q in zip(m, d)], color=c, alpha=.12, lw=0)
      ax.plot(xs, m, color=c, lw=1.8, marker=mk, ms=4.6, mec="white", mew=.5, label=lb({"enuf": "enuf (random rows)", "rdr1": "rdr1 (random rows)", "rdr2": "rdr2 (asks about odd rows)"}[h]))
    ax.plot(xs, [M(s, "max") for s in ss], color=DIM, lw=1.2, ls=(0, (4, 3)), label=lb("guess max (always the commonest class)"))
    ax.annotate(f"{'SE' if se else 'non-SE'} ({len(ss)})", (x0 - .4, 103.5), fontsize=11, fontweight="bold", va="bottom", annotation_clip=False)
    ax.annotate("   ".join(f"{h} {M_:.0f}%" for h, M_ in [(h, mean(M(s, h) for s in ss)) for h in INKS] + [("guess max", mean(M(s, "max") for s in ss))]) + f"   @{median(R[s]['k'] for s in ss):.0f}",
                (x0 - .4, 103.5), xytext=(88, 0), textcoords="offset points", color=DIM, va="bottom", annotation_clip=False)
    print(f"{lab} {'SE' if se else 'non-SE'} {len(ss)}", {h: round(mean(M(s, h) for s in ss), 1) for h in (*INKS, "max")}, "median k", median(R[s]["k"] for s in ss), "mean k", round(mean(R[s]["k"] for s in ss), 1),
          "| knee rdr1 median", median(R[s]["k1"] for s in ss), "| rows seen median", median(R[s]["seen"] for s in ss), "\n   ", vs("rdr2", "rdr1", ss), "|", vs("rdr2", "enuf", ss), "|", vs("rdr2", "max", ss), "|", vs("enuf", "max", ss))
    X += xs; names += [f"{short(s)} @{R[s]['k']}" for s in ss]; x0 = xs[-1] + 1
  ax.set_title(f"{lab} ({len(X)} sets{', all non-SE' if b > 2 else ''})", loc="left", fontsize=12.5, fontweight="bold", pad=28)
  ax.set_xticks(X, names, rotation=90, fontsize=7.8 if b == 2 else 9); ax.set_xlim(-.6, X[-1] + .6); ax.set_ylim(0, 102); tidy(ax)
A[2].set_yticklabels([])
for ax in A[:2]: ax.set_ylabel("% right on held-out rows", color=DIM)
fig.text(.045, .97, f"Same number of labels each, {len(R)} data sets: rdr2, rdr1 and enuf at rdr2's knee", fontsize=15, fontweight="bold")
fig.text(.045, .95, "Mean of 5x2 cross-validation. Bands: ±1 sd. @k after a name: labels used by every learner, set by rdr2's knee (after the means: the median k). Sorted by enuf's score.", color=DIM)
h, l = A[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper left", bbox_to_anchor=(.037, .945), ncol=4, frameon=False, fontsize=11)
fig.savefig("rdr2-acc.png", dpi=140, facecolor="white")

# -- 2. where is the knee? --
real = {s: rise(s) >= 5 for s in R}
order = sorted(R, key=lambda s: (not real[s], R[s]["k"], abs(rise(s))))
fig, axes = plt.subplots(12, 12, figsize=(17, 16.5), sharey=True)
for ax in axes.flat: ax.axis("off")
for ax, s in zip(axes.flat, order):
  ax.axis("on"); r = R[s]
  for x in (10, 100, 1000): ax.axvline(x, color=GRID, lw=.7, zorder=0)
  for a in ("rdr1", "rdr2"):
    c = r["curve"][a]; ax.plot(list(c), list(c.values()), color=INKS[a][0], lw=1.4, marker="." if len(c) < 2 else None, ms=5)
  if real[s]:
    ax.axvline(r["k"], color=INK, lw=.9, ls=":"); ax.plot([r["k"]], [r["curve"]["rdr2"][r["k"]]], "o", color=INK, ms=4)
  ax.set_facecolor("#f1f1ee" if r["se"] else "white"); ax.set_ylim(0, 103); ax.set_xscale("log"); ax.set_xlim(2, 1250)
  ax.set_xticks([10, 100, 1000], ["10", "100", "1000"]); ax.set_yticks([0, 50, 100]); ax.minorticks_off(); ax.tick_params(labelsize=6, length=2, pad=1)
  ax.set_title(f"{short(s, 13)} ({r['nk']}) {'@' + str(r['k']) if real[s] else '–'}", fontsize=7.5, loc="left", pad=2)
  for k in ("top", "right"): ax.spines[k].set_visible(False)
n = sum(real.values())
fig.text(.03, .982, "Where is the knee?  % right on held-out rows against labels used (log scale, same for all)", fontsize=15, fontweight="bold")
fig.text(.03, .967, f"The {n} sets with a knee come first, fewest labels first. The other {len(R) - n} rise by under 5 points, so have no knee (–). Dot: rdr2's knee. (Number of classes.) Shaded: SE.", color=DIM, fontsize=11)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=INKS[a][0], lw=2) for a in ("rdr2", "rdr1")], ["rdr2 (asks about odd rows)", "rdr1 (labels every row)"], loc="upper left", bbox_to_anchor=(.024, .965), ncol=2, frameon=False, fontsize=11)
fig.subplots_adjust(left=.03, right=.99, top=.925, bottom=.02, hspace=.5, wspace=.15); fig.savefig("rdr2-knee.png", dpi=130, facecolor="white")
K = [R[s]["k"] for s in R if real[s]]
print("real knees", n, "median", median(K), "mean", round(mean(K), 1), "<=50", sum(k <= 50 for k in K), "<=100", sum(k <= 100 for k in K), "max", max(K), "| no knee by group", {g: f"{sum(not real[s] for s in R if f(R[s]))}/{sum(1 for s in R if f(R[s]))}" for g, f in {"2 SE": lambda r: r["se"], "2 non": lambda r: r["nk"] == 2 and not r["se"], "3-6": lambda r: 2 < r["nk"] < 7, "7+": lambda r: r["nk"] > 6}.items()})
T = [s for s in R if real[s]]; print("real-knee sets:", {a: round(mean(M(s, a) for s in T), 1) for a in (*INKS, "max")}, "curve end rdr2", round(mean(list(R[s]["curve"]["rdr2"].values())[-1] for s in T), 1), vs("rdr2", "rdr1", T), "|", vs("rdr2", "enuf", T))
print("all:", {a: round(mean(M(s, a) for s in R), 1) for a in (*INKS, "max")}, vs("rdr2", "rdr1", list(R)), "|", vs("rdr2", "enuf", list(R)))
