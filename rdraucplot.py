#!/usr/bin/env -S python3 -B
"""rdraucplot: runs/rdrauc.pkl -> auc-all.png, auc-at-knee.png, auc-knee.png, plus the tables.
usage: ~/.venvs/plot/bin/python -B rdraucplot.py"""
import pickle
from statistics import mean, median, stdev
from rdr2rep import same, ci
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R0 = pickle.load(open("runs/rdrauc.pkl", "rb")); R = {s: r for s, r in R0.items() if r}
print("sets", len(R), "skipped (one class in every test half):", [s for s in R0 if not R0[s]])
INK, DIM, GRID = "#191919", "#666666", "#e4e4e2"
INKS = dict(enuf=("#f47230", "o"), rdr=("#a3277a", "D"), rdr2=("#257de0", "s"), rdr1=("#00b894", "^"), rdr3=("#c2255c", "D"), rdr0=("#00b894", "^"), rde=("#257de0", "s"), rde1=("#00b894", "^"), rde2=("#2d3436", "v"), rde3=("#2d3436", "v"))
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
GROUPS = {"2 non-SE": lambda r: r.nk == 2 and not r.se, "2 SE": lambda r: r.se, "3-6": lambda r: 2 < r.nk < 7, "7+": lambda r: r.nk > 6}
def short(s, n=19):
  for x in ("analcatdata_", "-service-center", "-authentication"): s = s.replace(x, "")
  return s[:n]
allof = {s: {a: [g.all[a] for g in r.runs] for a in r.runs[0].all} for s, r in R.items()}
accof = {s: {a: [g.acc[a] for g in r.runs] for a in r.runs[0].acc} for s, r in R.items()}
kneeof = {s: r.knee for s, r in R.items()}
def vs(V, a, b, ss):
  w = [0, 0, 0]
  for s in ss: x, y = V[s][a], V[s][b]; w[1 if same(x, y) else 0 if mean(x) > mean(y) else 2] += 1
  return f"{a} v {b} {w} " + ci([mean(V[s][a]) - mean(V[s][b]) for s in ss])
def tidy(ax):
  ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
  for k in ("top", "right"): ax.spines[k].set_visible(False)

def big(out, V, lines, title, sub, tag):
  fig = plt.figure(figsize=(16, 13.2))
  g = fig.add_gridspec(2, 2, width_ratios=[25, 14.5], hspace=.62, wspace=.06, left=.045, right=.99, top=.845, bottom=.135)
  A = [fig.add_subplot(g[0, :]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])]
  for ax, (lab, a, b) in zip(A, (("2 classes", 2, 2), ("3 to 6 classes", 3, 6), ("7 to 48 classes", 7, 99))):
    x0, X, names = 0, [], []
    for se in (False, True):
      ss = sorted([s for s in R if a <= R[s].nk <= b and R[s].se == se], key=lambda s: -mean(V[s]["enuf"]))
      if not ss: continue
      if x0: ax.axvline(x0 + .5, color=DIM, lw=1.2, ls=(0, (5, 4))); x0 += 2
      xs = list(range(x0, x0 + len(ss)))
      for h, l in lines.items():
        c, mk = INKS[h]; m = [mean(V[s][h]) for s in ss]; d = [stdev(V[s][h]) if len(V[s][h]) > 1 else 0 for s in ss]
        ax.fill_between(xs, [p - q for p, q in zip(m, d)], [min(100, p + q) for p, q in zip(m, d)], color=c, alpha=.1, lw=0)
        ax.plot(xs, m, color=c, lw=1.7, marker=mk, ms=4.4, mec="white", mew=.5, label=None if x0 else l)
      ax.annotate(f"{'SE' if se else 'non-SE'} ({len(ss)})", (x0 - .4, 101.5), fontsize=11, fontweight="bold", va="bottom", annotation_clip=False)
      ax.annotate("   ".join(f"{h} {mean(mean(V[s][h]) for s in ss):.0f}" for h in lines) + (f"   @{median(R[s].k for s in ss):.0f}" if tag else ""),
                  (x0 - .4, 101.5), xytext=(88, 0), textcoords="offset points", color=DIM, va="bottom", annotation_clip=False)
      X += xs; names += [short(s) + (f" @{R[s].k}" if tag else f" ({R[s].nk})" if b > 2 else "") for s in ss]; x0 = xs[-1] + 1
    ax.axhline(50, color=DIM, lw=1.2, ls=(0, (4, 3)), label="guess max (always 50)")
    ax.set_title(f"{lab} ({len(X)} sets{', all non-SE' if b > 2 else ''})", loc="left", fontsize=12.5, fontweight="bold", pad=28)
    ax.set_xticks(X, names, rotation=90, fontsize=7.8 if b == 2 else 9); ax.set_xlim(-.6, X[-1] + .6); ax.set_ylim(30, 101); tidy(ax)
  A[2].set_yticklabels([])
  for ax in A[:2]: ax.set_ylabel("AUC on held-out rows (axis starts at 30)", color=DIM)
  fig.text(.045, .97, title, fontsize=15, fontweight="bold"); fig.text(.045, .95, sub, color=DIM)
  h, l = A[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper left", bbox_to_anchor=(.037, .945), ncol=5, frameon=False, fontsize=11)
  fig.savefig(out, dpi=140, facecolor="white")
big("auc-all.png", allof, dict(enuf="enuf", rdr="rdr", rdr1="rdr1", rdr2="rdr2 (asks for under half the labels)"),
    f"AUC with all the training rows, {len(R)} data sets", "Mean of 5x2 cross-validation, classes weighted by frequency. Bands: ±1 sd. Sorted by enuf's AUC. (Number of classes.)", False)
big("auc-at-knee.png", kneeof, dict(enuf="enuf (random rows)", rdr1="rdr1 (random rows)", rdr2="rdr2 (asks about odd rows)"),
    f"AUC with the same few labels each, {len(R)} data sets: at rdr2's knee", "Mean of 5x2 cross-validation. Bands: ±1 sd. @k after a name: labels used by every learner, set by the knee of rdr2's AUC curve (after the means: the median k).", True)

# rdr3 = rdr2 with every leaf voting ("near" in runs/rdr3try.pkl)
R3 = pickle.load(open("runs/rdr3try.pkl", "rb"))
for s in R: allof[s]["rdr3"] = [g["near"] for g in R3[s]["all"]]; kneeof[s] = {**kneeof[s], "rdr3": [g["near"] for g in R3[s]["knee"]]}
big("rdr3-all.png", allof, dict(enuf="enuf (all labels)", rdr1="rdr1 (all labels)", rdr2="rdr2 (under half the labels)", rdr3="rdr3 (rdr2's labels, all leaves vote)"),
    f"AUC with all the training rows, {len(R)} data sets, now with rdr3", "Mean of 5x2 cross-validation, classes weighted by frequency. Bands: ±1 sd. Sorted by enuf's AUC. (Number of classes.)", False)
big("rdr3-knee.png", kneeof, dict(enuf="enuf (random rows)", rdr1="rdr1 (random rows)", rdr2="rdr2 (asks about odd rows)", rdr3="rdr3 (rdr2's rows, all leaves vote)"),
    f"AUC with the same few labels each, {len(R)} data sets: at rdr2's knee, now with rdr3", "Mean of 5x2 cross-validation. Bands: ±1 sd. @k after a name: labels used by every learner, set by the knee of rdr2's AUC curve (after the means: the median k).", True)

# rdr0 and rde, from rdetest.py all. Each run: knee auc, knee leaves, auc, leaves, % asked
RE = pickle.load(open("runs/rde.pkl", "rb"))
for s in R:
  for a, A in (("rdr0", "RDR0"), ("rdr3", "RDR3"), ("rde", "RDE")):
    kneeof[s][a], allof[s][a] = [x[0] for x in RE[s][A]], [x[2] for x in RE[s][A]]
big("rde-all.png", allof, dict(enuf="enuf (all labels)", rdr0="rdr0 (all labels)", rdr3="rdr3 (under half the labels)", rde="rde (no tree, about half the labels)"),
    f"AUC with all the training rows, {len(R)} data sets: with and without a tree", "Mean of 5x2 cross-validation, classes weighted by frequency. Bands: ±1 sd. Sorted by enuf's AUC. (Number of classes.)", False)
big("rde-knee.png", kneeof, dict(enuf="enuf (random rows)", rdr0="rdr0 (random rows)", rdr3="rdr3 (asks about odd rows)", rde="rde (no tree, asks about odd rows)"),
    f"AUC with the same few labels each, {len(R)} data sets: with and without a tree", "Mean of 5x2 cross-validation. Bands: ±1 sd. @k after a name: labels used by every learner, set by the knee of rdr2's AUC curve (after the means: the median k).", True)
for lab, V in (("rde all", allof), ("rde knee", kneeof)):
  print("\n##", lab)
  for g, f in {"ALL": lambda r: 1, **GROUPS}.items():
    ss = [s for s in R if f(R[s])]; print(f"{g} ({len(ss)})", " ".join(f"{a} {mean(mean(V[s][a]) for s in ss):.1f}" for a in ("enuf", "rdr0", "rdr3", "rde")), end=" ")
    for a, b in (("rde", "enuf"), ("rde", "rdr3"), ("rdr3", "enuf"), ("rde", "rdr0")):
      w = [0, 0, 0]
      for s in ss:
        x, y = V[s][a], V[s][b]; d = mean(x) - mean(y); w[1 if abs(d) <= .35*((stdev(x)**2 + stdev(y)**2)/2)**.5 else 0 if d > 0 else 2] += 1
      print(f"| {a} v {b} {w[0]}/{w[1]}/{w[2]} {ci([mean(V[s][a]) - mean(V[s][b]) for s in ss])}", end=" ")
    print()
print("asked", {a: round(mean(mean(x[4] for x in RE[s][a]) for s in R), 1) for a in ("RDR3", "RDE")}, "size median knee/all", {a: [round(median(mean(x[j] for x in RE[s][a]) for s in R), 1) for j in (1, 3)] for a in ("RDR3", "RDE")})
print("rde worst v rdr3, all:", sorted((round(mean(allof[s]["rde"]) - mean(allof[s]["rdr3"]), 1), s) for s in R)[:5], "knee:", sorted((round(mean(kneeof[s]["rde"]) - mean(kneeof[s]["rdr3"]), 1), s) for s in R)[:5])

# today's best of each kind: enuf, rdr3 (tree), rde (no tree), rde1 (rde on enuf)
R1 = pickle.load(open("runs/rde1.pkl", "rb"))
for s in R: kneeof[s]["rde1"], allof[s]["rde1"] = [x[0] for x in R1[s]["RDE1"]], [x[2] for x in R1[s]["RDE1"]]
R3 = pickle.load(open("runs/rde3x2.pkl", "rb"))
for s in R: kneeof[s]["rde3"], allof[s]["rde3"] = [x[0] for x in R3[s][0]["RDE3"]], [x[2] for x in R3[s][0]["RDE3"]]
big("sota-all.png", allof, dict(enuf="enuf (all labels)", rdr3="rdr3 (tree)", rde="rde (no tree)", rde1="rde1 (rde on enuf)", rde3="rde3 (growing tree)"),
    f"AUC with all the training rows, {len(R)} data sets: enuf v rdr3 v rde v rde1 v rde3", "Mean of 5x2 cross-validation, classes weighted by frequency. Bands: ±1 sd. Sorted by enuf's AUC. rdr3, rde, rde1 ask for under half the labels. (Number of classes.)", False)
big("sota-knee.png", kneeof, dict(enuf="enuf (random rows)", rdr3="rdr3 (tree)", rde="rde (no tree)", rde1="rde1 (rde on enuf)", rde3="rde3 (growing tree)"),
    f"AUC with the same few labels each, {len(R)} data sets: enuf v rdr3 v rde v rde1 v rde3", "Mean of 5x2 cross-validation. Bands: ±1 sd. @k after a name: labels used by every learner, set by the knee of rdr2's AUC curve (after the means: the median k).", True)
B3 = dict(enuf="enuf", rdr3="rdr3 (tree)", rde3="rde3 (growing tree, fast)")
big("best3-all.pdf", allof, {**B3, "enuf": "enuf (all labels)"}, f"AUC with all the training rows, {len(R)} data sets: enuf v rdr3 v rde3",
    "Mean of 5x2 cross-validation, classes weighted by frequency. Bands: ±1 sd. Sorted by enuf's AUC. rdr3 and rde3 ask for under half the labels. (Number of classes.)", False)
big("best3-knee.pdf", kneeof, {**B3, "enuf": "enuf (random rows)"}, f"AUC with the same few labels each, {len(R)} data sets: enuf v rdr3 v rde3",
    "Mean of 5x2 cross-validation. Bands: ±1 sd. @k after a name: labels used by every learner, set by the knee of rdr2's AUC curve.", True)
from bisect import bisect
def cliffs(xs, ys):
  d = sum(bisect(ys, x) - (len(ys) - bisect(ys, x, True)) for x in xs); return abs(d) / (len(xs) * len(ys))
def ks(xs, ys):
  n, m = len(xs), len(ys)
  return max(abs(bisect(xs, v, True) / n - bisect(ys, v, True) / m) for v in xs + ys) / ((n + m) / (n * m)) ** .5
def same(xs, ys):                       # different only if BOTH tests say so
  xs, ys = sorted(xs), sorted(ys); return cliffs(xs, ys) <= .195 or ks(xs, ys) <= 1.36
print("\n## best3: times ranked #1; top tier = statistically same as the best (Cliff's delta <= .195 or KS <= 1.36)")
for lab, V in (("all rows", allof), ("knee", kneeof)):
  for g, f in {"ALL": lambda r: 1, **GROUPS}.items():
    ss = [s for s in R if f(R[s])]; top, tier = dict.fromkeys(B3, 0), dict.fromkeys(B3, 0)
    for s_ in ss:
      best = max(B3, key=lambda a: mean(V[s_][a])); top[best] += 1
      for a in B3:
        tier[a] += same(V[s_][a], V[s_][best])
    print(f"{lab:8} {g:9} ({len(ss):3})  #1: " + " ".join(f"{a} {top[a]:3}" for a in B3) + "  | top tier: " + " ".join(f"{a} {tier[a]:3}" for a in B3)
      + "  | mean: " + " ".join(f"{a} {mean(mean(V[s_][a]) for s_ in ss):.1f}" for a in B3))

for lab, V in (("sota all", allof), ("sota knee", kneeof)):
  print("\n##", lab)
  for g, f in {"ALL": lambda r: 1, **GROUPS}.items():
    ss = [s for s in R if f(R[s])]; print(f"{g} ({len(ss)})", " ".join(f"{a} {mean(mean(V[s][a]) for s in ss):.1f}" for a in ("enuf", "rdr3", "rde", "rde1", "rde3")), end=" ")
    for a, b in (("rde3", "enuf"), ("rde3", "rdr3"), ("rde3", "rde"), ("rde3", "rde1")):
      w = [0, 0, 0]
      for s in ss:
        x, y = V[s][a], V[s][b]; d = mean(x) - mean(y); w[1 if abs(d) <= .35*((stdev(x)**2 + stdev(y)**2)/2)**.5 else 0 if d > 0 else 2] += 1
      print(f"| {a} v {b} {w[0]}/{w[1]}/{w[2]}", end=" ")
    print()
    A4 = ("enuf", "rdr3", "rde", "rde1", "rde3"); top, tier = dict.fromkeys(A4, 0), dict.fromkeys(A4, 0)
    for s_ in ss:
      best = max(A4, key=lambda a: mean(V[s_][a])); top[best] += 1
      for a in A4:
        x, y = V[s_][a], V[s_][best]
        tier[a] += mean(y) - mean(x) <= .35 * ((stdev(x)**2 + stdev(y)**2) / 2) ** .5
    print("    #1:", " ".join(f"{a} {top[a]}" for a in A4), "|  top tier (within .35 sd of best):", " ".join(f"{a} {tier[a]}" for a in A4))

rise = lambda s, a="rdr2": (lambda v: v[-1] - v[0])(list(R[s].curve[a].values()))
real = {s: rise(s) >= 5 for s in R}; order = sorted(R, key=lambda s: (not real[s], R[s].k, abs(rise(s))))
fig, axes = plt.subplots(12, 12, figsize=(17, 16.5), sharey=True)
for ax in axes.flat: ax.axis("off")
for ax, s in zip(axes.flat, order):
  ax.axis("on"); r = R[s]; ax.axhline(50, color=DIM, lw=.7, ls=(0, (4, 3)))
  for x in (10, 100, 1000): ax.axvline(x, color=GRID, lw=.7, zorder=0)
  for a in ("rdr1", "rdr2"): c = r.curve[a]; ax.plot(list(c), list(c.values()), color=INKS[a][0], lw=1.4, marker="." if len(c) < 2 else None, ms=5)
  if real[s]: ax.axvline(r.k, color=INK, lw=.9, ls=":"); ax.plot([r.k], [r.curve["rdr2"][r.k]], "o", color=INK, ms=4)
  ax.set_facecolor("#f1f1ee" if r.se else "white"); ax.set_ylim(30, 102); ax.set_xscale("log"); ax.set_xlim(2, 1250)
  ax.set_xticks([10, 100, 1000], ["10", "100", "1000"]); ax.set_yticks([50, 75, 100]); ax.minorticks_off(); ax.tick_params(labelsize=6, length=2, pad=1)
  ax.set_title(f"{short(s, 13)} ({r.nk}) {'@' + str(r.k) if real[s] else '–'}", fontsize=7.5, loc="left", pad=2)
  for k in ("top", "right"): ax.spines[k].set_visible(False)
n = sum(real.values())
fig.text(.03, .982, "Where is the knee, by AUC?  AUC on held-out rows against labels used (log scale, same for all)", fontsize=15, fontweight="bold")
fig.text(.03, .967, f"The {n} sets with a knee come first, fewest labels first. The other {len(R) - n} rise by under 5 points, so have no knee (–). Dot: rdr2's knee. Dashes: 50, guess max. (Number of classes.) Shaded: SE.", color=DIM, fontsize=11)
fig.legend([Line2D([], [], color=INKS[a][0], lw=2) for a in ("rdr2", "rdr1")], ["rdr2 (asks about odd rows)", "rdr1 (labels every row)"], loc="upper left", bbox_to_anchor=(.024, .965), ncol=2, frameon=False, fontsize=11)
fig.subplots_adjust(left=.03, right=.99, top=.925, bottom=.02, hspace=.5, wspace=.15); fig.savefig("auc-knee.png", dpi=130, facecolor="white")

# -- tables for the ten findings --
def show(lab, V, arms, pairs):
  print(f"\n## {lab}")
  for g, f in {"ALL": lambda r: 1, **GROUPS}.items():
    ss = [s for s in R if f(R[s])]; print(f"{g} ({len(ss)})", " ".join(f"{a} {mean(mean(V[s][a]) for s in ss):.1f}" for a in arms)); [print("     ", vs(V, a, b, ss)) for a, b in pairs]
show("accuracy, to check against before", accof, ("enuf", "rdr", "rdr1", "rdr2"), ())
fifty = {s: {**allof[s], "max": [50.0] * len(allof[s]["enuf"])} for s in R}
show("1-3 all rows", fifty, ("enuf", "rdr", "rdr1", "rdr2", "coin"), (("enuf", "max"), ("rdr1", "max"), ("rdr1", "enuf"), ("rdr1", "rdr"), ("rdr2", "rdr1"), ("rdr2", "coin"), ("rdr", "enuf")))
show("4-6 parts", allof, ("rdr0", "fixed", "rdr1", "sd", "miss2", "miss3"), (("fixed", "rdr0"), ("rdr1", "fixed"), ("sd", "fixed"), ("miss2", "fixed"), ("miss3", "fixed")))
show("7 at knee", kneeof, ("enuf", "rdr1", "rdr2"), (("rdr1", "enuf"), ("rdr2", "enuf"), ("rdr2", "rdr1")))
print("\n## 8 equal labels")
for b in (10, 20, 38, 50, 100, 200):
  ss = [s for s in R if all(b in g.cut[a] for g in R[s].runs for a in ("rdr1", "rdr2", "coin", "enuf"))]
  if len(ss) < 5: continue
  V = {s: {a: [g.cut[a][b] for g in R[s].runs] for a in ("rdr1", "rdr2", "coin", "enuf")} for s in ss}
  print(f"@{b} ({len(ss)})", " ".join(f"{a} {mean(mean(V[s][a]) for s in ss):.1f}" for a in ("rdr1", "coin", "rdr2", "enuf")), "|", vs(V, "rdr2", "rdr1", ss), "|", vs(V, "rdr2", "coin", ss), "|", vs(V, "rdr2", "enuf", ss))
print("labels asked", round(mean(mean(g.cut["rdr2"]["n"] / g.cut["rdr1"]["n"] for g in R[s].runs) for s in R), 2))
print("\n## 9 knees"); K = [R[s].k for s in R if real[s]]
print("real", n, "median", median(K), "mean", round(mean(K), 1), "<=50", sum(k <= 50 for k in K), "<=100", sum(k <= 100 for k in K), "max", max(K), "| no knee", {g: f"{sum(not real[s] for s in R if f(R[s]))}/{sum(1 for s in R if f(R[s]))}" for g, f in GROUPS.items()})
print("rise rdr1 median by group", {g: round(median(rise(s, "rdr1") for s in R if f(R[s])), 1) for g, f in GROUPS.items()}, "rdr1 rises >=5:", sum(rise(s, "rdr1") >= 5 for s in R))
print("at knee", round(mean(R[s].curve["rdr2"][R[s].k] for s in R if real[s]), 1), "end", round(mean(list(R[s].curve["rdr2"].values())[-1] for s in R if real[s]), 1))
print("\n## 10 stopping")
at = lambda g, b: g.cut["rdr2"].get(b, g.cut["rdr2"]["end"])
for lab, S in (("all", list(R)), ("knee", [s for s in R if real[s]]), ("no knee", [s for s in R if not real[s]])):
  E = [mean(g.cut["rdr2"]["end"] for g in R[s].runs) for s in S]; print(lab, len(S), "end", round(mean(E), 1), "labels", round(mean(mean(g.cut["rdr2"]["n"] for g in R[s].runs) for s in S), 1))
  for b in (25, 38, 60, 100): v = [mean(at(g, b) for g in R[s].runs) for s in S]; print(f"   fixed {b}: {mean(v):.1f}  v end {ci([x - y for x, y in zip(v, E)])}")
  v = [mean(g.stop[1] for g in R[s].runs) for s in S]; print(f"   own knee: labels {mean(mean(g.stop[0] for g in R[s].runs) for s in S):.1f} auc {mean(v):.1f} v end {ci([x - y for x, y in zip(v, E)])}")
