#!/usr/bin/env -S python3 -B
"beam : EXPERIMENT. beam search for conjunctions of bins, per class."
import glob, os, sys, random, multiprocessing
from itertools import combinations
exec(open("soft.py").read().split("def go(file)")[0])

def beam(idx, rows, ks, bs, sizes, keep=10):
  "row -> {class: z-score of the summed weights of matching rules}."
  N = len(rows); nb = len(bs); mask = [0] * nb; km = {}
  for i, (r, k) in enumerate(zip(rows, ks)):
    km[k] = km.get(k, 0) | (1 << i)
    for b in idx[id(r)]: mask[b] |= 1 << i
  full = (1 << N) - 1
  def cover(rule):                    # AND across columns, OR within one
    cols = {}
    for b in rule: cols[bs[b][0]] = cols.get(bs[b][0], 0) | mask[b]
    m = full
    for v in cols.values(): m &= v
    return m
  rules = {}
  for k, mk in km.items():
    nk = mk.bit_count(); p = nk / N
    def w(rule):
      m = cover(rule)
      return (p * m.bit_count() - (m & mk).bit_count()) / nk
    top = sorted(((w((b,)), (b,)) for b in range(nb)))[:keep]; best = top
    for size in range(2, sizes + 1):
      pool = sorted({b for _, rule in top for b in rule})
      top = sorted((w(c), c) for c in combinations(pool, size))[:keep]
      if not top: break
      best = sorted(best + top)[:keep]
    rules[k] = [(wt, {bs[b][0] for b in rule}, set(rule)) for wt, rule in best]
  def raw(r):
    mine = set(idx[id(r)]); cols = {bs[b][0] for b in mine}
    return {k: -sum(wt for wt, need, rule in rs
                    if need <= {bs[b][0] for b in mine & rule})
            for k, rs in rules.items()}
  st = {k: adds(raw(r)[k] for r in rows) for k in rules}
  size = mean(len(rule) for rs in rules.values() for _, _, rule in rs)
  return (lambda r: {k: (v - st[k][1]) / (sd(st[k]) + 1e-32) +
                     1e-6 * km[k].bit_count() / N
                     for k, v in raw(r).items()}), size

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
    ks = [y(r) for r in rows]; hard = [{k: 1} for k in ks]
    fns = {"forest": classify(tbl, rows, None, 200),
           "all bins, summed": learnSoft(idx, rows, hard, nb, nb)}
    for sizes in (1, 2, 3, 4):
      n = f"beam, rules up to {sizes}"
      fns[n], g = beam(idx, rows, ks, bs, sizes)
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
  print(f"  {len(res)} files             auc q25 q50 q75 |"
        " acc q25 q50 q75 | mean bins per kept rule")
  for n in res[0]:
    a = [r[n][0] for r in res]; c = [r[n][1] for r in res]
    print(f"  {n:21} {q(a,25):5.0f} {q(a,50):3.0f} {q(a,75):3.0f} |"
          f" {q(c,25):7.0f} {q(c,50):3.0f} {q(c,75):3.0f} |"
          f" {q([r[n][2] for r in res], 50):5.1f}")
