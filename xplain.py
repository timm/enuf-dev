#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
xplain : columns become bins; bins become rules you can read.

Nothing here knows what a class or a quantity is.  A task supplies two
functions -- `weigh(idx, rows, ys, bs)` and `vote(rows, ys, w, m)` --
and this file runs the five verbs in order: bin, group, weigh, prune,
vote.  classify.py and regress.py each supply their pair.

What the two tasks chose, and why (every row is a measurement, not a
preference; see docs/rules.pdf and docs/regrules.pdf):

                 | classify                  | regress
  groups         | none: the classes already | grown while cuts pay,
                 | partition y, and x-cuts   | kept only if a holdout
                 | only fragment them        | prefers the tree
                 | (-0.9, -6.1, -0.24)       | (+9.3 over no groups)
  bins per attr  | one, the class's best:    | all of them: a quantity
                 | a class PEAKS somewhere   | is read off a CURVE
  pairs of bins  | yes, top 8 attributes     | no: -18.9, losing on 76
                 | (+2.4, 86 of 120 sets)    | of 94 sets
  prune          | eps = 0.1                 | eps = 0.1  (same knee)
  vote           | argmax of per-class       | group median + the
                 | z-scored tallies          | matched points

(c) 2027 Tim Menzies <timm@ieee.org>, MIT license
"""
from itertools import combinations
from data import add as inc, BIG, Num, adds, mean

shrink = lambda n, k: n / (n + k)   # damp the verdict of small samples

# -- rules: the whole learner, in the order it runs ------------------------
def rules(tbl, rows, y, weigh, vote, cuts=5, eps=.1, grouped=False):
  """bin, group, weigh, prune, vote.  `grouped` asks for regions in x.
  A task supplies weigh(idx, rows, ys, bs) -> (weights, matched) and
  vote(rows, ys, weights, matched) -> a function of one row."""
  bs, at_ = index(tbl, cuts)
  idx = {id(r): at_(r) for r in tbl.rows}
  ys = [y(r) for r in rows]
  def mk(rs, yy):
    w, matched = weigh(idx, rs, yy, bs)
    return vote(rs, yy, prune(w, eps), matched)
  return group(idx, rows, ys, bs, mk) if grouped else mk(rows, ys)

# -- bin: columns to bins --------------------------------------------------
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

def duos(mine, bs, attrs):
  "The (bin, bin) cells that a row's bins make, over `attrs`."
  mm = {bs[b][0]: b for b in mine if bs[b][0] in attrs}
  return [(mm[a1], mm[a2]) for a1, a2 in combinations(sorted(attrs), 2)
          if a1 in mm and a2 in mm]

# -- group: rows to regions ------------------------------------------------
# Only the numeric path asks for these: a discrete y already arrives in
# groups (its classes), and cutting those further only fragments them.
def cut(items, leaf):
  """Best (gain, bin, before): the bin whose in/out split drops the y
  spread most.  A Num carries (n, mu, m2), and m2 IS that spread, so
  the rest of the table is the parent minus this bin -- no second
  pass, and no sums rolled by hand."""
  def rest(a, b):
    "The Num of what b leaves of a: the parent minus one child."
    n = max(1, a[0] - b[0])
    return n, 0, a[2] - b[2] - b[0] * a[0] / n * (b[1] - a[1]) ** 2
  all = adds(y for _, _, y in items)
  inbin = {}
  for _, bs_, y in items:
    for b in bs_: inbin[b] = inc(inbin.get(b, Num()), y)
  best, bb = 0, None
  for b, num in inbin.items():
    if leaf <= num[0] <= all[0] - leaf:
      gain = all[2] - num[2] - rest(all, num)[2]
      if gain > best + 1e-12: best, bb = gain, b
  return best, bb, all[2]

def grow(idx, rows, ys, bs, mk, alpha=1/16, leaf=15, depth=6):
  "Split while a cut's gain is at least alpha of the node's diversity."
  def rec(items, d):
    gain, bb, div0 = (0, None, 1) if d == 0 or len(items) < 2 * leaf \
                     else cut(items, leaf)
    if bb is None or gain < alpha * (div0 + 1e-32):
      return ("leaf", mk([r for r, _, _ in items], [y for _, _, y in items]))
    return (bb, rec([it for it in items if bb in it[1]], d - 1),
                rec([it for it in items if bb not in it[1]], d - 1))
  t = rec([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def group(idx, rows, ys, bs, mk):
  "grow, kept only if a 30% holdout prefers the tree to one flat model."
  c = max(1, int(.7 * len(rows))); tr, va = rows[:c], rows[c:]
  if len(va) >= 10:
    ytr, yva = ys[:c], ys[c:]
    err = lambda f: mean(abs(f(r) - w) for r, w in zip(va, yva))
    if err(grow(idx, tr, ytr, bs, mk)) < err(mk(tr, ytr)):
      return grow(idx, rows, ys, bs, mk)
  return mk(rows, ys)

# -- prune: drop what is noise by the rule's own scale ---------------------
def prune(w, eps=.1):
  """Drop entries weaker than eps of their rule's strongest.  One knee
  serves both tasks: classify is free to 0.05 and -0.1 at 0.1; regress
  halves its entries for one point.  `w` is one points table, or one
  per class."""
  def cull(f):
    "Keep only what is at least eps of this rule's strongest weight."
    if not f: return f
    big = max(abs(v) for v in f.values())
    return {b: v for b, v in f.items() if abs(v) >= eps * big}
  vals = list(w.values())
  return ({c: cull(rule) for c, rule in w.items()}
          if vals and isinstance(vals[0], dict) else cull(w))

# -- Tests -----------------------------------------------------------------
def test_cuts():
  "Bins run from -BIG to BIG; each starts where the last one ended."
  bins = discretize(list(range(100)) + ["?"], 4)
  print(" ", bins)
  assert len(bins) == 4 and bins[0][0] == -BIG and bins[-1][1] == BIG
  assert all(a[1] == b[0] for a, b in zip(bins, bins[1:]))

def test_prune():
  "Pruning drops exactly the entries below eps of the strongest."
  out = prune({"a": {1: 1.0, 2: 0.5, 3: 0.04, 4: -0.2}}, .1)["a"]
  print(" ", out)
  assert set(out) == {1, 2, 4} and 3 not in out
  assert set(prune({1: 1.0, 2: 0.02}, .1)) == {1}

if __name__ == "__main__":
  from lib import cli, settings
  cli(settings(__doc__), globals())
