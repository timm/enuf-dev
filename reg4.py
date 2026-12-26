#!/usr/bin/env -S python3 -B
"""reg4 : EXPERIMENT. fourth round: tune the additive-median-interp model
(rounds, shrink) and add points for PAIRS of bins from the top attributes."""
import glob, json, os, sys, multiprocessing
import random
from itertools import combinations
from data import disty, mean, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg import med, TOPS, tname
from reg2 import order_of
from reg3 import additive, treed

def paired(idx, rows, ys, bs, order, P, base, rounds=2, k=4):
  "base model + median residual of each (bin, bin) cell of top-P attributes."
  top = order[:P]; pairs = list(combinations(top, 2))
  def cells(r):
    mine = {bs[b][0]: b for b in idx[id(r)] if bs[b][0] in top}
    return [(mine[a], mine[c]) for a, c in pairs if a in mine and c in mine]
  cs = [cells(r) for r in rows]
  pred = [base(r) for r in rows]; f = {}
  for _ in range(rounds):
    for j in range(len(pairs)):
      g = {}
      for i, c in enumerate(cs):
        for cell in c:
          if (bs[cell[0]][0], bs[cell[1]][0]) == pairs[j]:
            pred[i] -= f.get(cell, 0)
            g.setdefault(cell, []).append(ys[i] - pred[i])
      for cell, v in g.items(): f[cell] = med(v) * len(v) / (len(v) + k)
      for i, c in enumerate(cs):
        for cell in c:
          if (bs[cell[0]][0], bs[cell[1]][0]) == pairs[j]:
            pred[i] += f[cell]
  return lambda r: base(r) + sum(f.get(c, 0) for c in cells(r))

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1:   # config: one goal
      at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1   # many goals: use d2h
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    out = {}; idx = {}
    bs = list(xbins(tbl, 5)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      train = train[:4000]                     # harness hands N
      rows = perClass(train, 1000)             # learner keeps <=1000
      test = test[:1000]        # xval shuffled: same rows for all
      ys = [y(r) for r in rows]; mu = mean(ys); fns = {}
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      order = order_of(idx, rows, ys, bs)
      A = lambda top=10**9, rounds=3, k=2, rs=rows, yy=ys: additive(
        idx, rs, yy, bs, top, order, rounds, k, "median", 1, 0)
      for rounds in (1, 2, 3, 6, 12):
        fns[f"add rounds={rounds} k=2"] = A(rounds=rounds)
      for k in (0, 1, 4, 8):
        fns[f"add rounds=3 k={k}"] = A(k=k)
      for top in TOPS:
        fns[f"add top={tname(top)}"] = A(top=top)
      base = A()
      for P in (2, 3, 4, 6):
        fns[f"add + pairs of top {P}"] = paired(idx, rows, ys, bs, order,
                                                P, base)
      for top in (8, 4):
        b8 = A(top=top)
        fns[f"add top={top} + pairs of top 3"] = paired(
          idx, rows, ys, bs, order, 3, b8)
      for d in (1, 2, 3, 4):
        for leaf in (30, 60):
          fns[f"tree depth={d} leaf>={leaf} + add"] = treed(
            idx, rows, ys, bs, d,
            lambda rs, yy: A(rs=rs, yy=yy, k=4), leaf)
      for top in (8, 4, 2):
        fns[f"tree depth=2 + add top={top}"] = treed(
          idx, rows, ys, bs, 2, lambda rs, yy: A(top=top, rs=rs, yy=yy, k=4))
      b = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, fn in fns.items():
        out.setdefault(n, []).append(
          1 - mean(abs(fn(r) - y(r)) for r in test) / b)
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(100 * mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    import traceback
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-300:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
