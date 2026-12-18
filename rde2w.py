#!/usr/bin/env -S python3 -B
"""rde2w: rde2 + RDR's "difference list". When a guess is wrong, the new item
is written once with a weight per x column: how much its row differs, on that
column, from the case of the item that misled it. Distances to that item use
its weights. Old items are never changed. (Top items, with no parent: equal.)
 the.mix: 0 = equal weights (plain rde2), 1 = weights from the gaps alone.
usage: python3 -B rde2w.py      (anytime curves, 137 sets -> runs/rde2w.pkl)"""
import sys, pickle
from multiprocessing import Pool
from enuf import dist1
from rde2 import RDE2, the
the.__dict__.update(mix=.5)

class RDE2w(RDE2):
  def made(i, item, srow, steps):        # write the new item's weights, once
    if not steps: return
    case, xs = steps[-1][2].egs[0], i.cols.x
    gap = [dist1(i.cols.all[at], srow[at], case[at], scaled=True) for at in xs]
    z = sum(gap)
    item.w = [(at, (1 - the.mix) / len(xs) + (the.mix * g / z if z else the.mix / len(xs)))
              for at, g in zip(xs, gap)]

  def dist(i, srow, item):
    if not hasattr(item, "w"): return super().dist(srow, item)
    return min(sum(w * dist1(i.cols.all[at], srow[at], eg[at], scaled=True) ** the.p
                   for at, w in item.w) for eg in item.egs) ** (1 / the.p)

class Mix1(RDE2w):
  def made(i, *x): old = the.mix; the.mix = 1; super().made(*x); the.mix = old
class Mix25(RDE2w):
  def made(i, *x): old = the.mix; the.mix = .25; super().made(*x); the.mix = old

import rde2curve as C                  # set at import, so worker processes see it too
C.ARMS = dict(rde2=C.run2, **{f"w{n}": (lambda A: lambda *x: C.run2(*x, A=A))(A) for n, A in ((".25", Mix25), (".5", RDE2w), ("1", Mix1))})

if __name__ == "__main__":
  with Pool(8) as p: R = dict(p.imap_unordered(C.one, sorted(C.O, key=lambda s: -C.cells(s)), chunksize=1))
  old = pickle.load(open("runs/rde2curve.pkl", "rb"))
  assert all(abs(a["all"] - b["all"]) < 1e-9 for s in R for a, b in zip(R[s]["rde2"], old[s]["rde2"])), "rde2 changed"
  for s in R: R[s] = {"rde1": old[s]["rde1"], "rde1more5": old[s]["rde1more5"], **R[s]}
  pickle.dump(R, open("runs/rde2w.pkl", "wb")); print("DONE")
