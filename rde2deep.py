#!/usr/bin/env -S python3 -B
"""rde2deep: rde2, but the GUESS always walks down to the deepest level
(odd or not); only LEARNING stops at the first level where the row isn't odd.
usage: python3 -B rde2deep.py      (anytime curves, 137 sets -> runs/rde2deep.pkl)"""
import pickle
from multiprocessing import Pool
from enuf import scale, add, mid
from rde2 import RDE2, the

class Deep(RDE2):
  def walk(i, srow, learn=False):      # full depth; stats and learning only while odd
    steps, level, chain = [], i.top, True
    while level:
      ds = [(i.dist(srow, item), item) for item in level]
      d, item = min(ds, key=lambda p: p[0])
      odd = item.seen[0] < 2 or d > mid(item.seen)
      if learn and chain: item.seen = add(item.seen, d)
      steps += [(level, ds, item, odd)]
      chain = chain and odd and len(level) >= the.m
      level = item.kids
    return steps

  def add(i, row):
    i.cols.all = [add(c, x) for c, x in zip(i.cols.all, row)]
    srow = scale(i.cols, row); steps = i.walk(srow, learn=True); guess = i.vote(steps)
    cut = next((j + 1 for j, (lv, _, _, odd) in enumerate(steps) if not odd or len(lv) < the.m), len(steps))
    if i.ask(steps): i.label(row, srow, steps[:cut], guess)
    return guess

class Local(Deep):                      # ask if odd for the deepest item met;
  def walk(i, srow, learn=False):        # stats kept for every item met
    steps, level = [], i.top
    while level:
      ds = [(i.dist(srow, item), item) for item in level]
      d, item = min(ds, key=lambda p: p[0])
      odd = item.seen[0] < 2 or d > mid(item.seen)
      if learn: item.seen = add(item.seen, d)
      steps += [(level, ds, item, odd)]
      level = item.kids
    return steps
  def ask(i, steps): return not steps or steps[-1][3]
  def add(i, row):                       # wrong: a new item under the deepest one
    i.cols.all = [add(c, x) for c, x in zip(i.cols.all, row)]
    srow = scale(i.cols, row); steps = i.walk(srow, learn=True); guess = i.vote(steps)
    if i.ask(steps): i.label(row, srow, steps, guess)
    return guess

class Fired(RDE2):                      # RDR's rule: store if the case that FIRED was wrong
  def label(i, row, srow, steps, guess):  # (the closest item met), not if the vote was wrong
    near = steps[-1][2] if steps else None
    super().label(row, srow, steps, {} if near is None or near.klass != row[i.cols.klass] else {near.klass: 1})

class FiredDeep(Deep, Fired): pass

class Beam(FiredDeep):                  # guess and "fired" from a beam of `b` paths
  b = 3
  def beam(i, srow):                     # -> {id: (d, item, expanded?)}
    met, front = {}, list(i.top)
    while front:
      for item in front:
        if id(item) not in met: met[id(item)] = [i.dist(srow, item), item, False]
      best = sorted((met[id(x)] for x in front), key=lambda m: m[0])[:i.b]
      front = []
      for m in best:
        if m[1].kids: m[2] = True; front += m[1].kids
    return met
  def vote(i, steps, met=None):          # unexpanded items vote with ks, expanded with own
    if met is None: return super().vote(steps)
    n, out = sum(i.ks.values()), dict.fromkeys(i.ks, 0)
    for d, item, opened in met.values():
      c = item.own if opened else item.ks
      if m := sum(c.values()):
        for k in out:
          out[k] += (c.get(k, 0) + the.more * i.ks[k] / n) / (m + the.more) / (the.near + d) ** the.w
    z = sum(out.values()); return {k: v / z for k, v in out.items()} if z else out
  def add(i, row):
    i.cols.all = [add(c, x) for c, x in zip(i.cols.all, row)]
    srow = scale(i.cols, row); steps = i.walk(srow, learn=True)
    met = i.beam(srow) if i.top else {}
    guess = i.vote(steps, met)
    cut = next((j + 1 for j, (lv, _, _, odd) in enumerate(steps) if not odd or len(lv) < the.m), len(steps))
    if i.ask(steps):
      near = min(met.values(), key=lambda m: m[0])[1] if met else None
      k = row[i.cols.klass]
      RDE2.label(i, row, srow, steps[:cut], {} if near is None or near.klass != k else {k: 1})
    return guess
  def votes(i, row):
    srow = scale(i.cols, row); return i.vote(None, i.beam(srow) if i.top else {})

class Beam5(Beam): b = 5

import rde2curve as C                  # set at import, so worker processes see it too
C.ARMS = dict(fireddeep=lambda *x: C.run2(*x, A=FiredDeep), beam3=lambda *x: C.run2(*x, A=Beam), beam5=lambda *x: C.run2(*x, A=Beam5))

if __name__ == "__main__":
  with Pool(8) as p: R = dict(p.imap_unordered(C.one, sorted(C.O, key=lambda s: -C.cells(s)), chunksize=1))
  old = pickle.load(open("runs/rde2curve.pkl", "rb"))
  assert all(abs(a["all"] - b["all"]) < 1e-9 for s in R for a, b in zip(R[s]["fireddeep"], pickle.load(open("runs/rde2fired.pkl", "rb"))[s]["fireddeep"])), "fireddeep changed"
  for s in R: R[s] = {"rde1": old[s]["rde1"], "rde1more5": old[s]["rde1more5"], **R[s]}
  pickle.dump(R, open("runs/rde2beam.pkl", "wb")); print("DONE")
