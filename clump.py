#!/usr/bin/env -S python3 -B
"clump : EXPERIMENT. one tree -> clumps of rows; a short rule per clump."
import glob, os, sys, random, multiprocessing
exec(open("soft.py").read().split("def go(file)")[0])
from classify import binned, distb, tree
from data import o

def clumps(tbl, rows, stop):
  "Leaves of one distance tree over rows (all x columns)."
  z, _, its = binned(tbl, rows, lambda r: r, 16)
  out = []
  def walk(t):
    if type(t) is o: walk(t.near); walk(t.far)
    else: out.append([r for _, r in t])
  walk(tree(its, distb(list(z.items())), stop, lambda its: its))
  return out

def clumper(tbl, idx, rows, y, nb, stop, top):
  "row -> {class: score}: best matching clump of each majority class."
  gs = clumps(tbl, rows, stop); gid = {}; major = {}
  for g, rs in enumerate(gs):
    n = {}
    for r in rs: gid[id(r)] = g; n[y(r)] = n.get(y(r), 0) + 1
    major[g] = max(n, key=n.get)
  fn = learnSoft(idx, rows, [{gid[id(r)]: 1} for r in rows], nb, top)
  def votes(r):
    out = {}
    for g, v in fn(r).items():
      k = major[g]; out[k] = max(out.get(k, -1e9), v)
    return out
  return votes, len(gs)

def go(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  bs = list(xbins(tbl, 5)); cols = {}; nb = len(bs)
  for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
  idx = {id(r): [i for a, c in cols.items() for i in c
                 if within(r[a], bs[i][1], bs[i][2])] for r in tbl.rows}
  y = lambda r: r[at]; out = {}; ng = {}
  for train, test in xval(tbl.rows, 5):
    rows = perClass([r for r in train if y(r) != "?"], 200, y)
    test = [r for r in test[:1000] if y(r) != "?"]
    hard = [{y(r): 1} for r in rows]
    fns = {"forest": classify(tbl, rows, None, 200),
           "1 rule/class k4": learnSoft(idx, rows, hard, nb, 4),
           "1 rule/class k8": learnSoft(idx, rows, hard, nb, 8)}
    for stop in (100, 50, 25):
      for top in (4, 8):
        n = f"clumps<={stop} k{top}"
        fns[n], g = clumper(tbl, idx, rows, y, nb, stop, top)
        ng.setdefault(n, []).append(g)
    for n, fn in fns.items():
      got = [(fn(r), y(r)) for r in test]
      out.setdefault(n, []).append(
        (mean(auc([(v.get(c, 0 if n == "forest" else -1e9), k == c)
                   for v, k in got]) for c in {k for _, k in got}),
         mean(max(v, key=v.get) == k for v, k in got)))
  return {n: [100 * mean(x[i] for x in v) for i in (0, 1)] +
             [mean(ng.get(n, [0]))] for n, v in out.items()}

if __name__ == "__main__":
  random.seed(2)
  quick = [l.split()[-1] for l in open(os.path.expanduser("~/tmp/full.out"))
           if int(l.split()[-2]) < 30 and int(l.split()[-3]) > 100]
  files = [os.path.expanduser("~/gits/moot/classify/") + f
           for f in random.sample(sorted(quick), 20)]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    res = pool.map(go, files)
  q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
  print(f"  {len(res)} files          auc q25 q50 q75 | acc q25 q50 q75"
        " | median rules")
  for n in res[0]:
    a = [r[n][0] for r in res]; c = [r[n][1] for r in res]
    print(f"  {n:16} {q(a,25):7.0f} {q(a,50):3.0f} {q(a,75):3.0f} |"
          f" {q(c,25):7.0f} {q(c,50):3.0f} {q(c,75):3.0f} |"
          f" {q([r[n][2] for r in res], 50):5.0f}")
