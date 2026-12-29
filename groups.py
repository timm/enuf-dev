#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
groups : runs the five verbs in order -- bin, group, weigh, prune,
vote.  This file HOLDS two: the driver (enuf) and prune; bin is
data.py's, and the task verbs arrive as parameters --
weigh(rows, ys, bs, idx) -> (weights, matched) and
vote(weights, matched, rows, ys) -> a function of one row --
supplied by classify.py, regress.py and optimize.py (regression
alone also supplies a group).  Nothing here knows what a class or
a quantity is.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license
"""
from data import add as inc, adds, bin, mean, Num

shrink = lambda n, k: n / (n + k)   # damp the verdict of small samples

# -- enuf: the whole learner, in the order it runs -------------------------
def enuf(tbl, rows, y, weigh, vote, group=None, cuts=5, eps=.1):
  """bin, group, weigh, prune, vote.  A task supplies its verbs:
  weigh(rows, ys, bs, idx) -> (weights, matched),
  vote(weights, matched, rows, ys) -> a function of one row, and,
  optionally, group(rows, ys, rule, bs, idx) -> that same kind of
  function, one rule per region (only regression has one).  For
  speed, ys = [y(r)...] is computed once, and idx caches row -> bins."""
  bs, at_ = bin(tbl, cuts)
  idx = {id(r): at_(r) for r in tbl.rows}
  ys = [y(r) for r in rows]
  def rule(rs, yy):
    w, matched = weigh(rs, yy, bs, idx)
    return vote(prune(w, eps), matched, rs, yy)
  return group(rows, ys, rule, bs, idx) if group else rule(rows, ys)

# -- bin: a row's bins ---------------------------------------------------
# `bin` is data.py's: it knows nothing of the verbs below, and
# optimize.py wants it without wanting any of them.
def label(idx, rows, ys, maker):
  "Per bin, a Num or Sym of the y values of the rows it holds."
  g = {}
  for r, y in zip(rows, ys):
    for b in idx[id(r)]: g[b] = inc(g.get(b, maker()), y)
  return g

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
