#!/usr/bin/env -S python3 -B
"""rdr3curve: rdr3 on the same streams as rde2curve.py. Each row is
classified by the current model BEFORE it learns from that row.
rde1 and rde1more5 come from runs/rde2curve.pkl.
usage: python3 -B rdr3curve.py      (saves runs/rdr3curve.pkl)"""
import pickle
from multiprocessing import Pool
import rde2curve as C
import rdr3, rde3
def runr(names, rows, at):                       # guess, then learn
  m, got = rdr3.RDR3(names), []
  for r in rows: v = m.votes(r) if m.root else {}; m.add(r); got += [(r[at], v, m.asked)]
  return got, m.ks
C.ARMS = dict(rdr3=runr, rde3=lambda *x: C.run2(*x, A=rde3.RDE3))   # at import: workers see it
if __name__ == "__main__":
  with Pool(8) as p: R = dict(p.imap_unordered(C.one, sorted(C.O, key=lambda s: -C.cells(s)), chunksize=1))
  old = pickle.load(open("runs/rde2curve.pkl", "rb"))
  for s in R: R[s] = {"rde1": old[s]["rde1"], "rde1more5": old[s]["rde1more5"], **R[s]}
  pickle.dump(R, open("runs/rdr3curve.pkl", "wb")); print("DONE")
