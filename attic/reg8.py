#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""reg8 : EXPERIMENT. what goes INSIDE each group.

reg6/reg7 settled how to cut the rows: a supervised bin split, two to
eight groups.  This file keeps that cut and varies the theory inside
each group -- plain rules, rules plus pair corrections, rules twice
(boosting) -- and asks whether the depth can be picked per data set
from the training rows alone, since some tables want one group and
some want eight.

Usage: python3 -B reg8.py [N]
"""
import glob, json, os, sys, multiprocessing
from itertools import combinations
from data import disty, mean, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg import med
from reg2 import order_of
from reg3 import additive, treed
from reg4 import paired
from reg7 import boosted

def pick(idx, rows, ys, bs, mk, depths, leaf=30):
  "Choose a depth on the train rows alone: fit on 70%, score on 30%."
  n = len(rows); c = max(1, int(.7 * n))
  tr, va = rows[:c], rows[c:]
  if len(va) < 10: return 0   # too few rows to judge: do not group
  ytr, yva = ys[:c], ys[c:]
  best, bd = None, depths[0]
  for d in depths:
    f = treed(idx, tr, ytr, bs, d, mk, leaf) if d else mk(tr, ytr)
    e = mean(abs(f(r) - w) for r, w in zip(va, yva))
    if best is None or e < best: best, bd = e, d
  return bd

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    out = {}
    # 10 bins resolve a big table; on a small one they are noise, so
    # let the table's size say how finely to cut it.
    nb = 10 if len(tbl.rows) >= 500 else 5
    bs = list(xbins(tbl, nb)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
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
      def add8(rs, yy):
        o = order_of(idx, rs, yy, bs) if len(rs) > 30 else order
        return additive(idx, rs, yy, bs, 8, o, 3, 2, "median", 1, 0)
      def addpair(rs, yy):
        o = order_of(idx, rs, yy, bs) if len(rs) > 30 else order
        b = additive(idx, rs, yy, bs, 8, o, 3, 2, "median", 1, 0)
        return paired(idx, rs, yy, bs, o, 3, b) if len(rs) > 60 else b
      def boost2(rs, yy):
        o = order_of(idx, rs, yy, bs) if len(rs) > 30 else order
        return boosted(idx, rs, yy, bs, 8, o, 2)
      for nm, mk in (("add8", add8), ("add8+pairs", addpair), ("boost2", boost2)):
        for d in (2, 3, 5):
          fns[f"tree d={d} + {nm}"] = treed(idx, rows, ys, bs, d, mk, 15)
        fns[f"no tree + {nm}"] = mk(rows, ys)
      d = pick(idx, rows, ys, bs, add8, (0, 1, 2, 3, 5))
      fns["tree d=auto + add8"] = (treed(idx, rows, ys, bs, d, add8, 15)
                                   if d else add8(rows, ys))
      fns["_depth"] = (lambda v: (lambda r: v))(d)
      mu = mean(ys)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, f in fns.items():
        if n == "_depth": out.setdefault(n, []).append(d); continue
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
