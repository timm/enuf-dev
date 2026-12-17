#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""rdrcurve: rdr accuracy on held-out rows as the labels arrive.
Nine panels, sorted by number of classes. Curves: mean +/- sd over a 10x10 cross-val, for rdr (bins cut
once, from all the training rows) and rdr(inc) (bins updated as rows
arrive; rows keep their first label). Horizontal lines: 10-way mean
(bar = sd) with every training row, for rdr and enuf's classify.
Writes out.png and out.pdf.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

Sets over CAP rows are sampled. Seconds are totals over the 100 runs
(bin + learn + test), not counting the work of drawing the curve.
usage: python3 -B rdrcurve.py [out.png [set ...]]
"""
import sys, random, glob, os
from time import perf_counter as now
from statistics import mean, stdev
from multiprocessing import Pool
import rdr
from enuf import o, the, data, clone, shuffle, binned, classify

SETS = """analcatdata_authorship audiology anneal banknote-authentication
car blood-transfusion-service-center iris diabetes soybean""".split()
CAP  = 2000
ROOT = os.path.expanduser("~/gits/moot/classify/**/")
INK, DIM, GRID = "#191919", "#666666", "#e4e4e2"
RDR, ENUF, INC = "#257de0", "#f47230", {16: "#00b894", 8: "#a3277a"}

def one(s):
  random.seed(the.seed); rdr.RESCORE = False
  t = data(glob.glob(f"{ROOT}{s}.csv", recursive=True)[0])
  at = t.cols.klass; rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  most = len(rows) - (len(rows) + 9) // 10     # smallest training set
  marks = sorted({1, 2, 3, 5, 8, 12} | {most * j // 30 for j in range(1,31)})
  marks = [m for m in marks if 0 < m <= most]
  curve, full, enuf, rules = {m: [] for m in marks}, [], [], []
  inc = {cuts: o(curve={m: [] for m in marks}, full=[], rules=[], secs=0)
         for cuts in (16, 8)}
  secs = [0, 0]
  for rep in range(10):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(10):
      test = p[k::10]; random.seed(rep * 10 + k + 1)
      train = shuffle([r for j, r in enumerate(p) if j % 10 != k])
      tb = clone(t, train); t0 = now(); _, bins = binned(tb)
      held = [(bins(r), r[at]) for r in test]
      def acc(root):
        go = rdr.walk(root)
        return 100 * mean(go(u)[0].klass == y for u, y in held)
      def watch(n, root):
        if n in curve:
          t1 = now(); curve[n] += [acc(root)]; secs[0] -= now() - t1
      root, n = rdr.rdr(tb, [(bins(r), r[at]) for r in train], watch)
      full += [acc(root)]; secs[0] += now() - t0; rules += [n]
      t0 = now(); guess = classify(tb)
      enuf += [100 * mean(guess(r) == r[at] for r in test)]
      secs[1] += now() - t0
      for cuts, g in inc.items():
        the.cuts = cuts; random.seed(rep * 10 + k + 1); t0 = now()
        add, label = rdr.incBins(tb)
        def accInc(root):                # label test rows with bins so far
          go = rdr.walk(root)
          return 100 * mean(go(label(r))[0].klass == r[at] for r in test)
        def watchInc(n, root):
          if n in g.curve:
            t1 = now(); g.curve[n] += [accInc(root)]; g.secs -= now() - t1
        root, n = rdr.rdr(tb, ((add(r), r[at]) for r in train), watchInc)
        g.full += [accInc(root)]; g.secs += now() - t0; g.rules += [n]
      the.cuts = 16
  return o(s=s, curve=curve, full=full, enuf=enuf, rules=mean(rules),
           inc=inc, secs=secs, nk=len({r[at] for r in rows}))

def band(ax, curve, color, label, alpha=.15):
  xs = list(curve); mu = [mean(curve[x]) for x in xs]
  sd = [stdev(curve[x]) for x in xs]
  ax.fill_between(xs, [max(0, m - d) for m, d in zip(mu, sd)],
                  [min(100, m + d) for m, d in zip(mu, sd)],
                  color=color, alpha=alpha, lw=0)
  ax.plot(xs, mu, color=color, lw=2, label=label)

def short(s):
  for x in ("analcatdata_", "-service-center", "-authentication"):
    s = s.replace(x, "")
  return s

def draw(got, out):
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  plt.rcParams.update({"font.size": 9, "text.color": INK,
    "axes.edgecolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
  fig, axes = plt.subplots(3, 3, figsize=(11, 10.9), sharey=True)
  for ax, g in zip(axes.flat, sorted(got, key=lambda g: (g.nk, g.s))):
    end = list(g.curve)[-1]
    band(ax, g.curve, RDR, "rdr (band: sd)")
    band(ax, g.inc[16].curve, INC[16], "rdr(inc), 16 bins (band: sd)")
    band(ax, g.inc[8].curve, INC[8], "rdr(inc), 8 bins", 0)
    for v, c, lab, pos in ((g.full, RDR, "rdr, 10-way mean", 1.03),
                           (g.inc[16].full, INC[16], None, 1.06),
                           (g.inc[8].full, INC[8], None, 1.09),
                           (g.enuf, ENUF, "enuf, 10-way mean", 1.12)):
      if lab: ax.axhline(mean(v), color=c, lw=1.3, ls=(0, (5, 3)),
                         label=lab)
      ax.errorbar([end * pos], [mean(v)], yerr=[stdev(v)], color=c,
                  lw=1.6, capsize=2.5, marker="o", ms=3.5)
    ax.set_xlim(0, end * 1.145); ax.set_ylim(0, 103)
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    ax.set_title(f"{short(g.s)} ({g.nk} classes)", loc="left",
                 fontsize=11, fontweight="bold", pad=42)
    say = lambda v, t: f"{mean(v):.0f} ±{stdev(v):.0f}, {t:.0f}s"
    ax.text(0, 1.03, f"rdr {say(g.full, g.secs[0])}, {g.rules:.0f} rules"
            f"     enuf {say(g.enuf, g.secs[1])}\n"
            + "\n".join(f"rdr(inc {c}) {say(i.full, i.secs)}, "
                        f"{mean(i.rules):.0f} rules"
                        for c, i in g.inc.items()),
            transform=ax.transAxes, color=DIM, fontsize=8.5)
  for ax in axes[:, 0]: ax.set_ylabel("% right, held-out rows", color=DIM)
  for ax in axes[-1]: ax.set_xlabel("labelled rows seen", color=DIM)
  h, l = axes.flat[0].get_legend_handles_labels()
  fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
  fig.tight_layout(rect=(0, 0, 1, .965), h_pad=1.6)
  out = os.path.splitext(out)[0]
  for x in (".png", ".pdf"):
    fig.savefig(out + x, dpi=170, facecolor="white"); print(out + x)

def main(out="rdr-curves.png", *sets):
  with Pool(5) as pool: got = pool.map(one, sets or SETS, chunksize=1)
  draw(got, out)
  return got

if __name__ == "__main__": main(*sys.argv[1:])
