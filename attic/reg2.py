#!/usr/bin/env -S python3 -B
"""reg2 : EXPERIMENT. second round: refinements of reg.py's winners.
No forest here, so fast."""
import glob, json, math, os, random, sys, multiprocessing
from data import adds, mean, sd, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg import banded, direct, bintree, profile, bander, med, TOPS, tname

def backfit(idx, rows, ys, bs, top, rounds=3, k=2, order=None):
  "Additive model on bins: each attribute's bins hold points; sum them."
  mu = mean(ys); N = len(rows)
  bins = [idx[id(r)] for r in rows]
  attrs = order[:top]; keep = set(attrs)
  byattr = {a: [next((b for b in bb if bs[b][0] == a), None) for bb in bins]
            for a in attrs}
  f = {}                                   # bin -> points
  pred = [mu] * N
  for _ in range(rounds):
    for a in attrs:
      col = byattr[a]; s = {}; n = {}
      for i, b in enumerate(col):
        if b is not None:
          res = ys[i] - pred[i] + f.get(b, 0)
          s[b] = s.get(b, 0) + res; n[b] = n.get(b, 0) + 1
      for i, b in enumerate(col):
        if b is not None: pred[i] -= f.get(b, 0)
      for b in s: f[b] = s[b] / (n[b] + k)
      for i, b in enumerate(col):
        if b is not None: pred[i] += f[b]
  return lambda r: mu + sum(f.get(b, 0) for b in idx[id(r)])

def order_of(idx, rows, ys, bs):
  "Attributes, most y-variance explained first."
  nb = len(bs); n = [0] * nb; s = [0] * nb; q = [0] * nb
  tot = adds(ys)[2] + 1e-32
  for r, y in zip(rows, ys):
    for b in idx[id(r)]: n[b] += 1; s[b] += y; q[b] += y * y
  w = {}
  for b in range(nb):
    if n[b]: w[bs[b][0]] = w.get(bs[b][0], 0) + q[b] - s[b] ** 2 / n[b]
  return sorted(w, key=lambda a: w[a])

def treefit(idx, rows, ys, bs, depth, top, order, leaf=30):
  "A shallow bin tree; an additive model (backfit) inside each leaf."
  nb = len(bs)
  def grow(items, d):
    n = len(items); tot = sum(y for _, _, y in items)
    def end():
      rs = [r for r, _, _ in items]; yy = [y for _, _, y in items]
      return ("leaf", backfit(idx, rs, yy, bs, top, 3, 4, order))
    if d == 0 or n < 2 * leaf: return end()
    cn = {}; cs = {}
    for _, bins, y in items:
      for b in bins: cn[b] = cn.get(b, 0) + 1; cs[b] = cs.get(b, 0) + y
    best, bb = 0, None
    for b, c in cn.items():
      if leaf <= c <= n - leaf:
        gain = cs[b] ** 2 / c + (tot - cs[b]) ** 2 / (n - c) - tot ** 2 / n
        if gain > best + 1e-12: best, bb = gain, b
    if bb is None: return end()
    return (bb, grow([it for it in items if bb in it[1]], d - 1),
                grow([it for it in items if bb not in it[1]], d - 1))
  t = grow([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None or type(tbl.cols.all[at]) is dict: return None
    y = lambda r: r[at]; out = {}; IDX = {}
    BS = {xb: list(xbins(tbl, xb)) for xb in (5, 10, 16)}
    def at_(bs):
      cols = {}
      for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
      return lambda r: [i for a, c in cols.items() for i in c
                        if within(r[a], bs[i][1], bs[i][2])]
    AT = {xb: at_(bs) for xb, bs in BS.items()}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train, 1000); test = test[:1000]
      ys = [y(r) for r in rows]; mu = mean(ys); fns = {}
      for xb, bs in BS.items():
        idx = IDX.setdefault(xb, {})
        for r in rows + test:
          if id(r) not in idx: idx[id(r)] = AT[xb](r)
        order = order_of(idx, rows, ys, bs)
        mk = direct(idx, rows, ys, bs)
        fns[f"x{xb} direct wavg+fit top=all"] = mk(10**9, 1, 1)
        fns[f"x{xb} bands frq B=10 top=all mix"] = banded(
          idx, rows, ys, bs, "frq", 10, 10**9)[1]
        for top in TOPS:
          for rounds in ((1, 3, 10) if top > 8 else (3,)):
            fns[f"x{xb} additive rounds={rounds} top={tname(top)}"] = \
              backfit(idx, rows, ys, bs, top, rounds, 2, order)
        for d in (1, 2, 3):
          for top in (10**9, 4):
            fns[f"x{xb} tree depth={d} + additive top={tname(top)}"] = \
              treefit(idx, rows, ys, bs, d, top, order)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, fn in fns.items():
        out.setdefault(n, []).append(
          1 - mean(abs(fn(r) - y(r)) for r in test) / base)
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(100 * mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    import traceback
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-300:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(4) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
