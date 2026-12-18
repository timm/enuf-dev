#!/usr/bin/env -S python3 -B
"""rde2: ripple-down examples, as a tree that grows (aboutrdr.md, section 5).
One stream, no train/test split. Each row: guess (scored), maybe ask, maybe
learn. A level holds up to `the.m` items. A row goes down a level only while
it is odd (further than usual from its closest item there). Asked if odd at
the top; stored only if the guess was wrong.
usage: python3 -B rde2.py data.csv ...    (prequential auc, 5 shuffles)"""
import sys, random
from statistics import mean
from enuf import *
from tree import aucs
the = o(seed=the.seed, m=10, keep=3, w=8, near=.05, more=.5)   # own copy: enuf's `the` is shared

def Item(row, k):          # egs: a few rows; seen: distances of rows met (x only)
  return o(egs=[row], klass=k, seen=Num(),   # own: labels counted here
           own={k: 1}, ks={k: 1}, kids=[])   # ks: labels counted here or below

class RDE2:
  def __init__(i, names): i.cols, i.top, i.ks = Tbl([names]).cols, [], {}

  def dist(i, srow, item):
    return min(distx(i.cols, srow, eg, scaled=True) for eg in item.egs)

  def walk(i, srow, learn=False):      # -> [(level, distances, closest, odd?)]
    steps, level = [], i.top
    while level:
      ds = [(i.dist(srow, item), item) for item in level]
      d, item = min(ds, key=lambda p: p[0])
      odd = item.seen[0] < 2 or d > mid(item.seen)
      if learn: item.seen = add(item.seen, d)
      steps += [(level, ds, item, odd)]
      if not odd or len(level) < the.m: break
      level = item.kids
    return steps

  def vote(i, steps):                  # all items met vote; each label counts once
    n, out = sum(i.ks.values()), dict.fromkeys(i.ks, 0)
    for j, (_, ds, closest, _) in enumerate(steps):
      for d, item in ds:               # an item we went below votes with `own`
        c = item.own if item is closest and j < len(steps) - 1 else item.ks
        if m := sum(c.values()):
          for k in out:
            out[k] += (c.get(k, 0) + the.more * i.ks[k] / n) / (m + the.more) / (the.near + d) ** the.w
    z = sum(out.values()); return {k: v / z for k, v in out.items()} if z else out

  def votes(i, row): return i.vote(i.walk(scale(i.cols, row)))   # guess only

  def ask(i, steps): return not steps or steps[0][3]             # odd at the top?

  def add(i, row):                     # -> the guess, made before any update
    i.cols.all = [add(c, x) for c, x in zip(i.cols.all, row)]
    srow = scale(i.cols, row); steps = i.walk(srow, learn=True); guess = i.vote(steps)
    if i.ask(steps): i.label(row, srow, steps, guess)
    return guess

  def label(i, row, srow, steps, guess):   # the only use of the klass
    k, up, where = row[i.cols.klass], [], i.top
    for level, _, item, odd in steps:      # find where a new item would go
      if odd and len(level) < the.m: where = level; break
      up += [item]; where = item.kids
    while len(where) >= the.m:
      item = min(where, key=lambda x: i.dist(srow, x)); up += [item]; where = item.kids
    add(i.ks, k)
    for item in up: add(item.ks, k)
    if not guess or k != max(guess, key=guess.get):                           # wrong: new item
      where += [Item(row, k)]; i.made(where[-1], srow, steps)
    else:                                                                     # right: count it
      item = up[-1] if up else steps[-1][2]
      add(item.own, k); item in up or add(item.ks, k)
      if item.klass == k and len(item.egs) < the.keep: item.egs += [row]

  def made(i, item, srow, steps): pass     # hook: a new item was just written
  def asked(i): return sum(i.ks.values())  # labels used so far
  def leaves(i, level=None):               # every item
    return [x for item in (i.top if level is None else level) for x in [item] + i.leaves(item.kids)]

def main(f):                           # prequential: guess, then learn
  t = data(f); at, out = t.cols.klass, []
  random.seed(the.seed)
  for _ in range(5):
    m, rows = RDE2(t.cols.names), shuffle(t.rows)
    got = [(r[at], m.add(r)) for r in rows]; ks = sorted(m.ks, key=str)
    out += [(aucs([(ks.index(y) if y in ks else -1, [v.get(k, 0) for k in ks]) for y, v in got]),
             100 * m.asked() / len(rows), len(m.leaves()))]
  print("auc {:.0f} asked {:.0f}% items {:.0f} ".format(*map(mean, zip(*out))) + f.split("/")[-1])

if __name__ == "__main__": [main(f) for f in sys.argv[1:]]
