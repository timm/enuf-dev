#!/usr/bin/env -S python3 -B
"""regpairs.py: do (bin, bin) cells help regression leaves, once groups
and eps-pruning exist?  Cells get the shrunk median residual of the
rows in both bins (reg4's move), pruned at the same eps as the points.
Usage: python3 -B etc/exp/regpairs.py [N]"""
import glob, json, os, sys, multiprocessing
from itertools import combinations
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
import bins
from bins import med
from classify import perClass
from data import disty, mean, Tbl
from lib import csv, xval
EPS = .1

def prune(f):
  if not f: return f
  big = max(abs(w) for w in f.values()) or 1
  return {b: w for b, w in f.items() if abs(w) >= EPS * big}

def cells(idx, rows, res, bs, attrs, k=4):
  "Cell -> shrunk median residual, for rows in both of the cell's bins."
  g = {}
  for r, e in zip(rows, res):
    for key in bins.duos(idx[id(r)], bs, attrs):
      g.setdefault(key, []).append(e)
  return {key: med(v) * bins.shrink(len(v), k)
          for key, v in g.items() if len(v) >= k}

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    cuts = 10 if len(tbl.rows) >= 500 else 5
    bs, at_ = bins.index(tbl, cuts)
    idx = {id(r): at_(r) for r in tbl.rows}
    out = {}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train[:4000], 1000)
      test = test[:1000]
      ys = [y(r) for r in rows]
      o = bins.order(idx, rows, ys, bs)
      def base_mk(rs, yy):
        oo = bins.order(idx, rs, yy, bs) if len(rs) > 30 else o
        mu, f = bins.backfit(idx, rs, yy, bs, oo, 3, 2)
        f = prune(f); mid = bins.mids(idx, rs, bs)
        return lambda r: mu + sum(bins.interp(f, mid, bs, r, b)
                                  for b in idx[id(r)])
      def pair_mk(rs, yy):
        oo = bins.order(idx, rs, yy, bs) if len(rs) > 30 else o
        mu, f = bins.backfit(idx, rs, yy, bs, oo, 3, 2)
        f = prune(f); mid = bins.mids(idx, rs, bs)
        flat = lambda r: mu + sum(bins.interp(f, mid, bs, r, b)
                                  for b in idx[id(r)])
        attrs = set(oo[:8])
        res = [w - flat(r) for r, w in zip(rs, yy)]
        cc = prune(cells(idx, rs, res, bs, attrs))
        out.setdefault("_cells", []).append(len(cc))
        return lambda r: flat(r) + sum(
          cc.get(key, 0) for key in bins.duos(idx[id(r)], bs, attrs))
      for nm, mk in (("add e=.1", base_mk), ("add+cells e=.1", pair_mk)):
        fn = bins.gate(idx, rows, ys, bs, mk)
        mu0 = mean(ys)
        base = mean(abs(mu0 - y(r)) for r in test) + 1e-32
        out.setdefault(nm, []).append(
          100 * (1 - mean(abs(fn(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
