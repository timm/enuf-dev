#!/usr/bin/env -S python3 -B
"""tiny : EXPERIMENT. print the tiny regression rule for one file:
start at the median; top attributes; one up-bin and one down-bin each."""
import os, sys, json
from data import mean, Tbl, within, xbins, BIG
from lib import csv
from reg import med
from reg2 import order_of

def tiny(tbl, rows, top=4, rounds=3, k=2):
  "(median y, [(points, at, lo, hi)]) from rows."
  at = tbl.cols.klass; ys = [r[at] for r in rows]
  bs = list(xbins(tbl, 5)); cols = {}
  for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
  idx = {id(r): [i for a, c in cols.items() for i in c
                 if within(r[a], bs[i][1], bs[i][2])] for r in rows}
  attrs = order_of(idx, rows, ys, bs)[:top]; mu = med(ys); N = len(rows)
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
  ok = set(); s = lambda b: abs(f[b]) * n[b] ** .5
  for a in attrs:
    up = [b for b in f if bs[b][0] == a and f[b] > 0]
    dn = [b for b in f if bs[b][0] == a and f[b] < 0]
    if up: ok.add(max(up, key=s))
    if dn: ok.add(max(dn, key=s))
  f = fit(ok)
  return mu, [(f[b], *bs[b]) for a in attrs for b in sorted(ok)
              if bs[b][0] == a]

def show(tbl, mu, rule):
  print(f"  start at {mu:g}")
  for w, at, lo, hi in rule:
    nm = tbl.cols.names[at]
    what = f"{nm} = {lo}" if lo == hi else f"{nm} < {hi:g}" if lo <= -BIG \
           else f"{nm} >= {lo:g}" if hi >= BIG else f"{lo:g} <= {nm} < {hi:g}"
    print(f"  {w:+8.2f}  if {what}")

if __name__ == "__main__":
  f = os.path.expanduser(sys.argv[1]); top = int(sys.argv[2])
  tbl = Tbl(csv(f)); mu, rule = tiny(tbl, tbl.rows, top)
  at = tbl.cols.klass
  guess = lambda r: mu + sum(w for w, a, lo, hi in rule if within(r[a], lo, hi))
  m = mean(r[at] for r in tbl.rows)
  sc = 1 - mean(abs(guess(r) - r[at]) for r in tbl.rows) / \
           mean(abs(m - r[at]) for r in tbl.rows)
  print(f"{os.path.basename(f)}, top {top} attributes, {len(rule)} lines,"
        f" score on its own training rows {100 * sc:.0f}")
  show(tbl, mu, rule)
