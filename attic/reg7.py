#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""reg7 : EXPERIMENT. push the supervised split that reg6 found best.

reg6 asked whether grouping the rows first helps the additive rules.
Distance clustering (y-blind) bought almost nothing; a supervised bin
split bought six points.  So this file tunes that split -- how deep,
how many bins, how big a leaf -- and asks two more questions:

  boost   fit `add`, then fit `add` again to what it got wrong
  pairs   the reg4 model: `add`, then points per (bin, bin) cell

Usage: python3 -B reg7.py [N]            (one json line per data set)
"""
import glob, json, os, sys, multiprocessing
from data import disty, mean, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg2 import order_of
from reg3 import additive, treed

def boosted(idx, rows, ys, bs, top, order, rounds=2):
  "add, then add on the residual: one law, then its corrections."
  fs = []; work = list(ys)
  for _ in range(rounds):
    o = order_of(idx, rows, work, bs)
    f = additive(idx, rows, work, bs, top, o, 3, 2, "median", 1, 0)
    fs.append(f)
    work = [w - f(r) for r, w in zip(rows, work)]
  return lambda r: sum(f(r) for f in fs)

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    out = {}
    for nb in (5, 10):
      bs = list(xbins(tbl, nb)); cols = {}
      for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
      at_ = lambda r, bs=bs, cols=cols: [i for a, c in cols.items() for i in c
                                         if within(r[a], bs[i][1], bs[i][2])]
      idx = {}
      for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
        train = train[:4000]
        rows = perClass(train, 1000)
        test = test[:1000]
        ys = [y(r) for r in rows]; fns = {}
        for r in rows + test:
          if id(r) not in idx: idx[id(r)] = at_(r)
        order = order_of(idx, rows, ys, bs)
        def mk(top, boost=1):
          def f(rs, yy):
            o = order_of(idx, rs, yy, bs) if len(rs) > 30 else order
            if boost > 1: return boosted(idx, rs, yy, bs, top, o, boost)
            return additive(idx, rs, yy, bs, top, o, 3, 2, "median", 1, 0)
          return f
        fns[f"b{nb} add top=8"] = mk(8)(rows, ys)
        fns[f"b{nb} boost2 top=8"] = mk(8, 2)(rows, ys)
        fns[f"b{nb} boost3 top=8"] = mk(8, 3)(rows, ys)
        for d in (3, 4, 5, 6):
          for lf in (15, 30):
            fns[f"b{nb} treed d={d} leaf>={lf} + add top=8"] = treed(
              idx, rows, ys, bs, d, mk(8), lf)
        for d in (4, 6):
          fns[f"b{nb} treed d={d} + boost2 top=8"] = treed(
            idx, rows, ys, bs, d, mk(8, 2), 30)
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
