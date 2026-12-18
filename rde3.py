#!/usr/bin/env -S python3 -B
"""rde3: ripple-down examples. One stream: each row is guessed (anytime),
then maybe labelled, then maybe remembered. Write-once knowledge: a case
and its label never change; only distance stats and counts move.
 - index : a tree; a level holds up to `m` items; a row goes down a level
           only while it is odd (further than usual) at the level above.
 - guess : a beam of `b` paths down the tree; every item met votes, weighted
           1/(near+d)^w. An item we looked inside votes with its own labels,
           others with all the labels below them: each label counts once.
 - ask   : only if the row is odd at the top level (needs no labels).
 - learn : RDR's rule: if the case that fired (the nearest met) has the
           wrong class, the row becomes a new case; else it is counted there.
usage: python3 -B rde3.py data.csv ...    (anytime auc, 5 shuffled streams)"""
import sys, random
from statistics import mean
from enuf import *
from tree import aucs
the = o(seed=the.seed, m=10, b=5, keep=3, w=8, near=.05, more=.5)   # own copy: enuf's is shared

def Item(row, k):          # egs: a few rows; seen: distances of rows met (x only)
  return o(egs=[row], klass=k, seen=Num(),   # own: labels counted here
           own={k: 1}, ks={k: 1}, kids=[])   # ks: labels counted here or below

class RDE3:
  def __init__(i, names): i.cols, i.top, i.ks = Tbl([names]).cols, [], {}

  def dist(i, srow, item):
    return min(distx(i.cols, srow, eg, scaled=True) for eg in item.egs)

  def path(i, srow):                   # down while odd: [(level, closest, odd?)]
    steps, level = [], i.top
    while level:
      d, item = min(((i.dist(srow, x), x) for x in level), key=lambda p: p[0])
      odd = item.seen[0] < 2 or d > mid(item.seen); item.seen = add(item.seen, d)
      steps += [(level, item, odd)]
      if not odd or len(level) < the.m: break
      level = item.kids
    return steps

  def beam(i, srow):                   # -> [[d, item, looked inside?]]
    met, front = {}, i.top
    while front:
      for x in front: met.setdefault(id(x), [i.dist(srow, x), x, False])
      best, front = sorted((met[id(x)] for x in front), key=lambda m: m[0])[:the.b], []
      for m in best:
        if m[1].kids: m[2] = True; front = front + m[1].kids
    return list(met.values())

  def guess(i, met):                   # all items met vote; each label counts once
    n, out = sum(i.ks.values()), dict.fromkeys(i.ks, 0)
    for d, item, inside in met:
      c = item.own if inside else item.ks
      if m := sum(c.values()):
        for k in out:
          out[k] += (c.get(k, 0) + the.more * i.ks[k] / n) / (m + the.more) / (the.near + d) ** the.w
    z = sum(out.values()); return {k: v / z for k, v in out.items()} if z else out

  def votes(i, row): return i.guess(i.beam(scale(i.cols, row)))   # guess only

  def add(i, row):                     # -> the guess, made before any update
    i.cols.all = [add(c, x) for c, x in zip(i.cols.all, row)]
    srow = scale(i.cols, row); steps, met = i.path(srow), i.beam(srow)
    guess = i.guess(met)
    if not steps or steps[0][2]:       # odd at the top: ask
      fired = min(met, key=lambda m: m[0])[1] if met else None
      i.learn(row, srow, steps, fired)
    return guess

  def learn(i, row, srow, steps, fired):   # the only use of the klass
    k, up, where = row[i.cols.klass], [], i.top
    for level, item, odd in steps:         # where a new case would go
      if odd and len(level) < the.m: where = level; break
      up += [item]; where = item.kids
    while len(where) >= the.m:
      item = min(where, key=lambda x: i.dist(srow, x)); up += [item]; where = item.kids
    add(i.ks, k)
    for item in up: add(item.ks, k)
    if not fired or fired.klass != k: where += [Item(row, k)]   # wrong: a new case
    else:                                                       # right: count it
      item = up[-1] if up else steps[-1][1]
      add(item.own, k); item in up or add(item.ks, k)
      if item.klass == k and len(item.egs) < the.keep: item.egs += [row]

  def asked(i): return sum(i.ks.values())  # labels used so far
  def leaves(i, level=None):               # every item
    return [x for item in (i.top if level is None else level) for x in [item] + i.leaves(item.kids)]

def main(f):                           # anytime: guess each row, then learn
  t = data(f); at, out = t.cols.klass, []
  random.seed(the.seed)
  for _ in range(5):
    m, rows = RDE3(t.cols.names), shuffle(t.rows)
    got = [(r[at], m.add(r)) for r in rows]; ks = sorted(m.ks, key=str)
    out += [(aucs([(ks.index(y) if y in ks else -1, [v.get(k, 0) for k in ks]) for y, v in got]),
             100 * m.asked() / len(rows), len(m.leaves()))]
  print("auc {:.0f} asked {:.0f}% items {:.0f} ".format(*map(mean, zip(*out))) + f.split("/")[-1])

if __name__ == "__main__": [main(f) for f in sys.argv[1:]]
