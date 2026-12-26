#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""reg6 : EXPERIMENT. cluster first, then one small rule set per cluster.

`add` fits one additive model to the whole table: points per bin, summed.
That model is one theory for one planet, and it cannot bend where the
table has regimes.  Here the rows are cut into a few groups first and
each group gets its own `add`.  Three ways to cut, all routing a test
row by x alone:

  clus   random poles, split at the median distance (y-blind)
  clusY  poles are the best and the worst row by y; a row joins the
         pole it sits nearer (y picks the poles, x routes the rows)
  treed  the existing supervised bin split, as the control

Depth d gives 2^d groups, so d=1 is two theories and d=2 is four.

Usage: python3 -B reg6.py [FILES]        (one json line per data set)
"""
import glob, json, os, sys, random, multiprocessing
from data import disty, mean, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg2 import order_of
from reg3 import additive, treed

# -- Cluster --------------------------------------------------------------
def jac(u, v):
  "1 - Jaccard of two bin sets: 0 if identical, 1 if nothing shared."
  return 1 - len(u & v) / (len(u | v) + 1e-32)

def clustered(idx, rows, ys, depth, leafmaker, leaf=30, byY=False):
  "Split on distance between bin sets; `leafmaker(rows, ys)` per group."
  def grow(items, d):
    n = len(items)
    end = lambda: ("leaf", leafmaker([r for r, _, _ in items],
                                     [y for _, _, y in items]))
    if d == 0 or n < 2 * leaf: return end()
    if byY:                      # y names the poles, x still routes
      s = sorted(items, key=lambda it: it[2])
      a, b = s[0][1], s[-1][1]
      near = [it for it in items if jac(a, it[1]) <= jac(b, it[1])]
      far = [it for it in items if jac(a, it[1]) > jac(b, it[1])]
      if len(near) < leaf or len(far) < leaf: return end()
      return ((a, b), grow(near, d - 1), grow(far, d - 1))
    pole = random.choice(items)[1]
    ds = sorted(jac(pole, it[1]) for it in items)
    cut = ds[len(ds) // 2]
    near = [it for it in items if jac(pole, it[1]) < cut]
    far = [it for it in items if jac(pole, it[1]) >= cut]
    if len(near) < leaf or len(far) < leaf: return end()
    return ((pole, cut), grow(near, d - 1), grow(far, d - 1))
  t = grow([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = set(idx[id(r)])
    while node[0] != "leaf":
      key = node[0]
      if byY: node = node[1] if jac(key[0], mine) <= jac(key[1], mine) else node[2]
      else:   node = node[1] if jac(key[0], mine) < key[1] else node[2]
    return node[1](r)
  return guess

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    out = {}; idx = {}
    bs = list(xbins(tbl, 5)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      train = train[:4000]
      rows = perClass(train, 1000)
      test = test[:1000]
      ys = [y(r) for r in rows]; fns = {}
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      order = order_of(idx, rows, ys, bs)
      # the leaf model: the same additive rules every other arm uses,
      # re-ordered inside the group it is fitted to
      def mk(top):
        def f(rs, yy):
          o = order_of(idx, rs, yy, bs) if len(rs) > 30 else order
          return additive(idx, rs, yy, bs, top, o, 3, 2, "median", 1, 0)
        return f
      fns["add top=4"] = mk(4)(rows, ys)       # the control, no groups
      fns["add top=8"] = mk(8)(rows, ys)
      for d in (1, 2, 3):
        for top in (4, 8):
          fns[f"clus d={d} + add top={top}"] = clustered(
            idx, rows, ys, d, mk(top))
          fns[f"clusY d={d} + add top={top}"] = clustered(
            idx, rows, ys, d, mk(top), byY=True)
          fns[f"treed d={d} + add top={top}"] = treed(
            idx, rows, ys, bs, d, mk(top))
      mu = mean(ys)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, f in fns.items():
        out.setdefault(n, []).append(
          100 * (1 - mean(abs(f(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    import traceback
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-200:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
