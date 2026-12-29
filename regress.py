#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
regress : what a numeric y asks of groups' five verbs.  Points for
          every bin of every attribute, backfit (a quantity is read
          off a curve), pruned, and summed onto a group's median --
          with the groups grown, since one additive model cannot bend
          where a table has regimes.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B regress.py [OPTIONS] [COMMANDS]   (read left to right)

OPTIONS:
  -file    csv data           = ~/gits/moot/optimize/misc/auto93.csv
  -bins    bins per x column  = 5

COMMANDS:"""
import groups
from data import add, adds, disty, bin, mean, med, Num, Tbl
from lib import cli, csv, settings

the = settings(__doc__)

# -- group: rows to regions ----------------------------------------------
# The one task-supplied group: a discrete y already arrives in groups
# (its classes); only a numeric y needs regions found in x.
spread = lambda num: num[2]   # the y scatter: n times the variance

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
    for b in bs_: inbin[b] = add(inbin.get(b, Num()), y)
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

# -- Learn ----------------------------------------------------------------
def order(idx, rows, ys, bs):
  "Attributes, most y-variance explained first."
  w = {}
  for b, num in sorted(groups.label(idx, rows, ys, Num).items()):
    w[bs[b][0]] = w.get(bs[b][0], 0) + num[2]
  return sorted(w, key=lambda a: w[a])

def backfit(idx, rows, ys, bs, attrs, rounds=3, k=2):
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
      for b, v in g.items(): f[b] = med(v) * groups.shrink(len(v), k)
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

def weigh(rows, ys, bs, idx):
  """Points for EVERY bin of every attribute, backfit: a quantity is
  read off a curve, so the whole dose-response matters (collapse it to
  one bin and the gradient is gone).  Cells of bin pairs were tried
  here and cost 18.9 points, losing on 76 of 94 sets."""
  mu, f = backfit(idx, rows, ys, bs, order(idx, rows, ys, bs))
  mid = mids(idx, rows, bs)
  # `w` arrives pruned: interpolate with THOSE weights, so a culled
  # bin neither scores nor drags its neighbour.
  return f, lambda r, w: mu + sum(interp(w, mid, bs, r, b)
                                  for b in idx[id(r)])

def vote(w, matched, rows, ys):
  "No election: the matched points added to the median ARE the answer."
  return lambda r: matched(r, w)

def rules(tbl, y, rows):
  """A function: row -> its guessed y.  Grouped: one additive model is
  one theory for the whole table and cannot bend where the table has
  regimes (+9.3 over no groups).  See groups.py for the five verbs."""
  cuts = 10 if len(tbl.rows) >= 500 else 5
  return groups.enuf(tbl, rows, y, weigh, vote, cuts, group=group)

# -- Tests ----------------------------------------------------------------
def test_rules():
  "The points table: every bin of the strongest attributes, backfit."
  tbl = Tbl(csv(the.file)); y = lambda r: disty(tbl, r)
  bs, at_ = bin(tbl, the.bins)
  idx = {id(r): at_(r) for r in tbl.rows}
  ys = [y(r) for r in tbl.rows]
  mu, f = backfit(idx, tbl.rows, ys, bs, order(idx, tbl.rows, ys, bs)[:4])
  print(f"  median {mu:.3f}, then:")
  for b, w in sorted(groups.prune(f, .1).items(), key=lambda z: -abs(z[1]))[:6]:
    a, lo, hi = bs[b]
    print(f"   {w:+7.3f}  if {tbl.cols.names[a]} = "
          f"{lo if lo == hi else f'{lo:g} .. {hi:g}'}")
  assert f

if __name__ == "__main__": cli(the, globals())
