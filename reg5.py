#!/usr/bin/env -S python3 -B
"""reg5 : EXPERIMENT. most readable regression rule: per attribute, only
its one (or two) strongest bins carry points; all other bins add nothing."""
import glob, json, os, sys, multiprocessing
from data import mean, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg import med, TOPS, tname
from reg2 import order_of
from reg3 import additive

def sparse(idx, rows, ys, bs, top, order, keep=1, rounds=3, k=2):
  "Fit points per bin; keep each attribute's strongest bin(s); refit those."
  mu = med(ys); attrs = order[:top]; N = len(rows)
  col = {a: [next((b for b in idx[id(r)] if bs[b][0] == a), None)
             for r in rows] for a in attrs}
  def fit(ok):
    f = {}; pred = [mu] * N
    for _ in range(rounds):
      for a in attrs:
        g = {}
        for i, b in enumerate(col[a]):
          if b is not None and (ok is None or b in ok):
            pred[i] -= f.get(b, 0); g.setdefault(b, []).append(ys[i] - pred[i])
        for b, v in g.items(): f[b] = med(v) * len(v) / (len(v) + k)
        for i, b in enumerate(col[a]):
          if b in g: pred[i] += f[b]
    return f
  f = fit(None); n = {}
  for a in attrs:
    for b in col[a]:
      if b is not None: n[b] = n.get(b, 0) + 1
  ok = set()
  for a in attrs:
    mine = [b for b in f if bs[b][0] == a]
    if not mine: continue
    s = lambda b: abs(f[b]) * n[b] ** .5
    if keep == 1: ok.add(max(mine, key=s))
    else:
      up = [b for b in mine if f[b] > 0]; dn = [b for b in mine if f[b] < 0]
      if up: ok.add(max(up, key=s))
      if dn: ok.add(max(dn, key=s))
  f = fit(ok)
  return lambda r: mu + sum(f.get(b, 0) for b in idx[id(r)])

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None or type(tbl.cols.all[at]) is dict: return None
    y = lambda r: r[at]; out = {}; idx = {}
    bs = list(xbins(tbl, 5)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train, 1000); test = test[:1000]
      ys = [y(r) for r in rows]; mu = mean(ys); fns = {}
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      order = order_of(idx, rows, ys, bs)
      for top in TOPS:
        fns[f"every bin, step, top={tname(top)}"] = additive(
          idx, rows, ys, bs, top, order, 3, 2, "median", 0, 0)
        for keep in (1, 2):
          fns[f"{keep} bin per attribute, top={tname(top)}"] = sparse(
            idx, rows, ys, bs, top, order, keep)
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
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv")),
                 key=os.path.getsize)
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
