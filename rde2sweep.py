#!/usr/bin/env -S python3 -B
"""rde2sweep: try rde2 settings on rde2test.py's streams.
usage: python3 -B rde2sweep.py out.pkl 'name=dict(...)' ...   e.g. 'k3=dict(keep=3)'"""
import sys, pickle
from multiprocessing import Pool
import rde2test as T
from rde2test import one_rde2
def arm(kw): return lambda *x: one_rde2(*x, **kw)
T.ARMS = {a.split("=", 1)[0]: arm(eval(a.split("=", 1)[1])) for a in sys.argv[2:]}
if __name__ == "__main__":
  todo = sorted(T.O, key=lambda s: -T.cells(s))
  with Pool(8) as p: R = dict(p.imap_unordered(T.one, todo, chunksize=1))
  old = pickle.load(open("runs/rde2.pkl", "rb"))
  for s in R: R[s] = {"rde1": old[s]["rde1"], **R[s]}
  pickle.dump(R, open(sys.argv[1], "wb")); print("DONE")
