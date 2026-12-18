#!/usr/bin/env -S python3 -B
"""rde3w: rde3 + RDR's difference list. A new case is written once with a
weight per x column: how much it differs, on that column, from the case that
fired wrongly. Distances to that case use its weights. Nothing old changes.
 mix: 0 = equal weights (plain rde3), 1 = weights from the gaps alone."""
from enuf import dist1
import rde3
from rde3 import RDE3, Item, the, add
the.mix = .5

class RDE3w(RDE3):
  def dist(i, srow, item):
    if not hasattr(item, "w"): return super().dist(srow, item)
    return min(sum(w * dist1(i.cols.all[at], srow[at], eg[at], scaled=True) ** 2
                   for at, w in item.w) for eg in item.egs) ** .5

  def learn(i, row, srow, steps, fired):
    k, up, where = row[i.cols.klass], [], i.top
    for level, item, odd in steps:
      if odd and len(level) < the.m: where = level; break
      up += [item]; where = item.kids
    while len(where) >= the.m:
      item = min(where, key=lambda x: i.dist(srow, x)); up += [item]; where = item.kids
    add(i.ks, k)
    for item in up: add(item.ks, k)
    if not fired or fired.klass != k:
      new = Item(row, k); where += [new]
      if fired:                                  # write its weights, once
        xs = i.cols.x
        gap = [dist1(i.cols.all[at], srow[at], fired.egs[0][at], scaled=True) for at in xs]
        z = sum(gap) or 1
        new.w = [(at, (1 - the.mix) / len(xs) + the.mix * g / z) for at, g in zip(xs, gap)]
    else:
      item = up[-1] if up else steps[-1][1]
      add(item.own, k); item in up or add(item.ks, k)
      if item.klass == k and len(item.egs) < the.keep: item.egs += [row]
