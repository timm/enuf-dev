#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
bins : columns become bins; bins become rules.

Everything here is a primitive; nothing here decides which primitives
a task should use.  Classification composes `profile` and `pairs`;
regression composes `pick`, `grouped` and `add`; optimization scores
bins against distance-to-heaven and keeps the top few.  Which
combination suits which task is an experimental result, not something
this file should guess.

(c) 2027 Tim Menzies <timm@ieee.org>, MIT license
"""
from itertools import combinations
from data import BIG, Num, Sym, add as inc, adds, mean, sd

med = lambda xs: sorted(xs)[len(xs) // 2]

# -- Columns to bins -------------------------------------------------------
def discretize(lst, bins=5):
  "(lo, hi) for up to `bins` equal-frequency bins, -BIG to BIG; skips '?'."
  lst = sorted(v for v in lst if v != "?")
  cuts = sorted(set(lst[::max(1, len(lst) // bins)][:bins]))[1:]
  return list(zip([-BIG] + cuts, cuts + [BIG]))

def xbins(tbl, bins=5):
  "Yield (at, lo, hi) for every bin of every x column."
  for at in tbl.cols.x:
    col = tbl.cols.all[at]
    if type(col) is dict:
      for x in col: yield at, x, x
    else:
      for lo, hi in discretize((r[at] for r in tbl.rows), bins):
        yield at, lo, hi

def within(x, lo, hi):
  "True if x is the symbol lo, or lo <= x < hi. Unknowns are never in."
  if x == "?": return False
  return x == lo if lo == hi else lo <= x < hi

def index(tbl, bins=5):
  "The bins, and a function: row -> which of those bins hold it."
  bs = list(xbins(tbl, bins)); cols = {}
  for i, (a, _, _) in enumerate(bs): cols.setdefault(a, []).append(i)
  return bs, lambda r: [i for a, c in cols.items() for i in c
                        if within(r[a], bs[i][1], bs[i][2])]

def label(idx, rows, ys, maker):
  "Per bin, a Num or Sym of the y values of the rows it holds."
  g = {}
  for r, y in zip(rows, ys):
    for b in idx[id(r)]: g[b] = inc(g.get(b, maker()), y)
  return g

# -- Bins to rules: numeric y ----------------------------------------------
def order(idx, rows, ys, bs):
  "Attributes, most y-variance explained first."
  w = {}
  for b, num in sorted(label(idx, rows, ys, Num).items()):
    w[bs[b][0]] = w.get(bs[b][0], 0) + num[2]
  return sorted(w, key=lambda a: w[a])

def backfit(idx, rows, ys, bs, attrs, rounds, k):
  "Points per bin: fit each attribute to what the rest leave over."
  mu = med(ys); f = {}; pred = [mu] * len(rows)
  byattr = {a: [next((b for b in idx[id(r)] if bs[b][0] == a), None)
                for r in rows] for a in attrs}
  for _ in range(rounds):
    for a in attrs:
      col = byattr[a]; g = {}
      for i, b in enumerate(col):
        if b is not None:
          pred[i] -= f.get(b, 0); g.setdefault(b, []).append(ys[i] - pred[i])
      for b, v in g.items(): f[b] = med(v) * len(v) / (len(v) + k)
      for i, b in enumerate(col):
        if b is not None: pred[i] += f[b]
  return mu, f

def mids(idx, rows, bs):
  "Each numeric bin's median x value: anchors for interpolation."
  xs = {}
  for r in rows:
    for b in idx[id(r)]:
      if bs[b][1] != bs[b][2]: xs.setdefault(b, []).append(r[bs[b][0]])
  return {b: med(v) for b, v in xs.items()}

def interp(f, mid, bs, r, b):
  "Points for bin b, slid toward the neighbour the row leans to."
  if b not in mid: return f.get(b, 0)
  a = bs[b][0]; v = r[a]; c = mid[b]
  o = b - 1 if v < c else b + 1
  if o not in mid or bs[o][0] != a or o not in f or mid[o] == c:
    return f.get(b, 0)
  t = min(1, max(0, (v - c) / (mid[o] - c)))
  return f.get(b, 0) + t * (f[o] - f.get(b, 0))

def add(idx, rows, ys, bs, top, o, rounds=3, k=2):
  "Numeric y: median, plus interpolated points per bin, backfit."
  attrs = o[:top]; keep = set(attrs)
  mu, f = backfit(idx, rows, ys, bs, attrs, rounds, k)
  mid = mids(idx, rows, bs)
  return lambda r: mu + sum(interp(f, mid, bs, r, b)
                            for b in idx[id(r)] if bs[b][0] in keep)

# -- Bins to rules: symbolic y ---------------------------------------------
def bests(g, nb, bs, nk, N, k):
  "For class k, (w, bin) of its best bin per attribute, strongest first."
  p = nk[k] / N; best = {}
  for b in range(nb):
    sym = g.get(b, {})
    w = (p * sum(sym.values()) - sym.get(k, 0)) / nk[k]
    a = bs[b][0]
    if a not in best or w < best[a][0]: best[a] = (w, b)
  return sorted(best.values())

def zscored(raw, rows, nk, N):
  "Each class's score as a z-score, so classes can be compared."
  st = {k: adds(raw(r)[k] for r in rows) for k in nk}
  return lambda r: {k: (v - st[k][1]) / (sd(st[k]) + 1e-32) + 1e-6 * nk[k] / N
                    for k, v in raw(r).items()}

def profile(idx, rows, ks, bs, top=10**9):
  "Symbolic y: per class, the best bin of each attribute, scored."
  N = len(rows); nk = adds(ks, Sym()); g = label(idx, rows, ks, Sym)
  rules = {k: dict((b, w) for w, b in bests(g, len(bs), bs, nk, N, k)[:top])
           for k in nk}
  raw = lambda r: {k: -sum(rule.get(b, 0) for b in idx[id(r)])
                   for k, rule in rules.items()}
  return zscored(raw, rows, nk, N)

def cells(idx, rows, ks, bs, attrs):
  "Per (bin, bin) cell of `attrs`, a Sym of the classes seen there."
  g = {}
  for r, k in zip(rows, ks):
    mine = {bs[b][0]: b for b in idx[id(r)] if bs[b][0] in attrs}
    for a1, a2 in combinations(sorted(attrs), 2):
      if a1 in mine and a2 in mine:
        key = (mine[a1], mine[a2]); g[key] = inc(g.get(key, Sym()), k)
  return g

def pairs(idx, rows, ks, bs, top=6, k=4):
  "profile, plus points for (bin, bin) cells of the top attributes."
  N = len(rows); nk = adds(ks, Sym()); g = label(idx, rows, ks, Sym)
  best = {c: bests(g, len(bs), bs, nk, N, c) for c in nk}
  singles = {c: dict((b, w) for w, b in best[c]) for c in nk}
  strong = {c: [bs[b][0] for _, b in best[c]][:top] for c in nk}
  duos = {}
  for c in nk:
    p = nk[c] / N
    duos[c] = {key: (p * sum(s.values()) - s.get(c, 0)) / nk[c]
                    * sum(s.values()) / (sum(s.values()) + k)
               for key, s in cells(idx, rows, ks, bs, set(strong[c])).items()
               if sum(s.values()) >= k}
  def raw(r):
    mine = idx[id(r)]; out = {}
    for c in nk:
      s = sum(singles[c].get(b, 0) for b in mine)
      mm = {bs[b][0]: b for b in mine if bs[b][0] in set(strong[c])}
      for a1, a2 in combinations(sorted(set(strong[c])), 2):
        if a1 in mm and a2 in mm: s += duos[c].get((mm[a1], mm[a2]), 0)
      out[c] = -s
    return out
  return zscored(raw, rows, nk, N)

# -- Rules per group -------------------------------------------------------
def cut(items, leaf):
  "The bin whose in/out split drops y-variance most, or None."
  n = len(items); tot = sum(y for _, _, y in items)
  cn = {}; cs = {}
  for _, bins_, y in items:
    for b in bins_: cn[b] = cn.get(b, 0) + 1; cs[b] = cs.get(b, 0) + y
  best, bb = 0, None
  for b, c in cn.items():
    if leaf <= c <= n - leaf:
      gain = cs[b] ** 2 / c + (tot - cs[b]) ** 2 / (n - c) - tot ** 2 / n
      if gain > best + 1e-12: best, bb = gain, b
  return bb

def grouped(idx, rows, ys, bs, depth, mk, leaf=15):
  "Split on `cut` bins, `depth` deep; mk(rows, ys) models each group."
  def grow(items, d):
    bb = None if d == 0 or len(items) < 2 * leaf else cut(items, leaf)
    if bb is None:
      return ("leaf", mk([r for r, _, _ in items], [y for _, _, y in items]))
    return (bb, grow([it for it in items if bb in it[1]], d - 1),
                grow([it for it in items if bb not in it[1]], d - 1))
  t = grow([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def pick(idx, rows, ys, bs, mk, depths=(0, 1, 2, 3, 5), leaf=15):
  "Choose a depth on the train rows alone: fit on 70%, score on 30%."
  n = len(rows); c = max(1, int(.7 * n))
  tr, va = rows[:c], rows[c:]
  if len(va) < 10: return 0
  ytr, yva = ys[:c], ys[c:]
  best, bd = None, depths[0]
  for d in depths:
    f = grouped(idx, tr, ytr, bs, d, mk, leaf) if d else mk(tr, ytr)
    e = mean(abs(f(r) - w) for r, w in zip(va, yva))
    if best is None or e < best: best, bd = e, d
  return bd
