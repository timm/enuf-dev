#!/usr/bin/env -S python3 -B
"""rde2odd: ask on the way down, not just at the leaf. Same streams as
rde2test.py, so rde1 and the leaf-only arms come from runs/rde2.pkl.
 any a : ask if, at any level met, d > mid(seen) + a*sd(seen)
usage: python3 -B rde2odd.py      (saves runs/rde2odd.pkl)"""
import pickle
from multiprocessing import Pool
import rde2test as T
from rde2test import one_rde2
ANY = dict(ask="any", a=0)
T.ARMS = {"leaf":       lambda *x: one_rde2(*x),
          "any":        lambda *x: one_rde2(*x, **ANY),
          "+keep3":     lambda *x: one_rde2(*x, **ANY, keep=3),
          "+exact":     lambda *x: one_rde2(*x, **ANY, exact=True),
          "+both":      lambda *x: one_rde2(*x, **ANY, keep=3, exact=True),
          "classic+both": lambda *x: one_rde2(*x, always=True, keep=3, exact=True)}
if __name__ == "__main__":
  todo = sorted(T.O, key=lambda s: -T.cells(s))
  with Pool(8) as p: R = dict(p.imap_unordered(T.one, todo, chunksize=1))
  old = pickle.load(open("runs/rde2.pkl", "rb"))
  assert all(abs(a[0] - b[0]) < 1e-9 for s in R for a, b in zip(R[s]["leaf"], old[s]["z0"])), "streams differ"
  for s in R: R[s] = {"rde1": old[s]["rde1"], **R[s], "classic": old[s]["classic"]}
  pickle.dump(R, open("runs/rde2odd.pkl", "wb")); print("DONE")
