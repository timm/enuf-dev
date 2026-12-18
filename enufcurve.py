#!/usr/bin/env -S python3 -B
"""enufcurve: enuf on the same streams as rde2curve.py. enuf is not
incremental, so it is rebuilt every 5% of the stream on ALL rows seen so far
(all labelled), and that model classifies the next 5% before the rebuild.
Merges with runs/rdr3curve.pkl.  usage: python3 -B enufcurve.py"""
import random, pickle
from multiprocessing import Pool
import rde2curve as C
from rdrauc import enufVotes
from enuf import the
STEP, TBL = 20, {}                                # rebuilds per stream; tables
def rune(names, rows, at, t=None):
  got, n, v = [], len(rows), None
  for j, r in enumerate(rows):
    if j and j % max(1, n // STEP) == 0 and len({x[at] for x in rows[:j]}) > 1:
      the.cuts = 16; random.seed(1); v = enufVotes(TBL.get(C.CURRENT) or TBL.setdefault(C.CURRENT, C.data(C.path(C.CURRENT))), rows[:j])
    got += [(r[at], v(r)[0] if v else {}, j)]
  return got, {r[at]: 1 for r in rows}
C.ARMS = dict(enuf=rune)
_one = C.one
def one(s): C.CURRENT = s; return _one(s)
if __name__ == "__main__":
  with Pool(8) as p: R = dict(p.imap_unordered(one, sorted(C.O, key=lambda s: -C.cells(s)), chunksize=1))
  old = pickle.load(open("runs/rdr3curve.pkl", "rb"))
  for s in R: R[s] = {**old[s], **R[s]}
  pickle.dump(R, open("runs/enufcurve.pkl", "wb")); print("DONE")
