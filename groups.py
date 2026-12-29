#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
groups : the five verbs -- bin, group, weigh, prune, vote.
Two run the same for every task (bin, prune); group is shared code
that only regression accepts; and nothing here knows what a class
or a quantity is.  A task supplies the last two as parameters --
weigh(rows, ys, bs, idx) -> (weights, matched) and
vote(weights, matched, rows, ys) -> a function of one row;
classify.py, regress.py and optimize.py each supply their pair.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license
"""
from data import add as inc, adds, bin, mean, Num

shrink = lambda n, k: n / (n + k)   # damp the verdict of small samples
spread = lambda num: num[2]         # the y scatter: n times the variance

# -- enuf: the whole learner, in the order it runs -------------------------
def enuf(tbl, rows, y, weigh, vote, cuts=5, eps=.1, grouped=False):
  """bin, group, weigh, prune, vote.  `grouped` asks for regions in x.
  A task supplies weigh(rows, ys, bs, idx) -> (weights, matched) and
  vote(weights, matched, rows, ys) -> a function of one row.  For
  speed, ys = [y(r)...] is computed once, and idx caches row -> bins."""
  bs, at_ = bin(tbl, cuts)
  idx = {id(r): at_(r) for r in tbl.rows}
  ys = [y(r) for r in rows]
  def rule(rs, yy):
    w, matched = weigh(rs, yy, bs, idx)
    return vote(prune(w, eps), matched, rs, yy)
  return group(rows, ys, rule, bs, idx) if grouped else rule(rows, ys)

# -- bin: a row's bins ---------------------------------------------------
# `bin` is data.py's: it knows nothing of the verbs below, and
# optimize.py wants it without wanting any of them.
def label(idx, rows, ys, maker):
  "Per bin, a Num or Sym of the y values of the rows it holds."
  g = {}
  for r, y in zip(rows, ys):
    for b in idx[id(r)]: g[b] = inc(g.get(b, maker()), y)
  return g

# -- group: rows to regions ------------------------------------------------
# Only the numeric path asks for these: a discrete y already arrives in
# groups (its classes), and cutting those further only fragments them.
def bestBin(items, leaf):
  """Best (gain, bin, before): the bin whose in/out split drops the y
  spread most.  One pass fills every bin's Num; after that, a gain is
  three lookups -- the out-side Num is the parent minus the child
  (`rest`), so no second pass, and no sums rolled by hand."""
  def rest(a, b):
    "The Num of what b leaves of a: the parent minus one child."
    n = max(1, a[0] - b[0])
    return n, 0, a[2] - b[2] - b[0] * a[0] / n * (b[1] - a[1]) ** 2
  all = adds(y for _, _, y in items)
  inbin = {}
  for _, bs_, y in items:
    for b in bs_: inbin[b] = inc(inbin.get(b, Num()), y)
  gain = lambda b: spread(all) - spread(inbin[b]) \
                   - spread(rest(all, inbin[b]))
  ok = [b for b in inbin if leaf <= inbin[b][0] <= all[0] - leaf]
  b = max(ok, key=gain, default=None)
  return (gain(b) if b is not None else 0), b, spread(all)

def _group(rows, ys, rule, bs, idx, alpha=1/16, leaf=15, depth=6):
  "Split while a bestBin's gain is at least alpha of the node's diversity."
  def rec(items, d):
    gain, bb, div0 = (0, None, 1) if d == 0 or len(items) < 2 * leaf \
                     else bestBin(items, leaf)
    if bb is None or gain < alpha * (div0 + 1e-32):
      return ("leaf", rule([r for r, _, _ in items],
                           [y for _, _, y in items]))
    return (bb, rec([it for it in items if bb in it[1]], d - 1),
                rec([it for it in items if bb not in it[1]], d - 1))
  t = rec([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def group(rows, ys, rule, bs, idx, grow=.7, few=10):
  "_group, kept only if a holdout prefers the tree to one flat model."
  n = max(1, int(grow * len(rows)))
  some, rest = rows[:n], rows[n:]
  if len(rest) >= few:
    err = lambda f: mean(abs(f(r) - w) for r, w in zip(rest, ys[n:]))
    if err(_group(some, ys[:n], rule, bs, idx)) < err(rule(some, ys[:n])):
      return _group(rows, ys, rule, bs, idx)
  return rule(rows, ys)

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
def test_prune():
  "Pruning drops exactly the entries below eps of the strongest."
  out = prune({"a": {1: 1.0, 2: 0.5, 3: 0.04, 4: -0.2}}, .1)["a"]
  print(" ", out)
  assert set(out) == {1, 2, 4} and 3 not in out
  assert set(prune({1: 1.0, 2: 0.02}, .1)) == {1}

if __name__ == "__main__":
  from lib import cli, settings
  cli(settings(__doc__), globals())
