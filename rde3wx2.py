#!/usr/bin/env -S python3 -B
"""rde3x2: rde3 on rdetest.py's 5x2 splits (train, then test; knee budgets),
to compare with enuf, rdr3, rde, rde1. Also times it.
usage: python3 -B rde2x2.py      (saves runs/rde3wx2.pkl)"""
import pickle
from time import process_time
from multiprocessing import Pool
import rdetest
from rdetest import O, cells
import sys
from rde3w import RDE3w as RDE2, the
the.__dict__.update(eval(sys.argv[2]) if len(sys.argv) > 2 else {})   # e.g. out.pkl 'dict(w=2)'
def one(s): c = process_time(); s, out = rdetest.one((s, (RDE2,))); return s, out, process_time() - c
if __name__ == "__main__":
  with Pool(8) as p: R = {s: (out, secs) for s, out, secs in p.imap_unordered(one, sorted(O, key=lambda s: -cells(s)), chunksize=1)}
  pickle.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "runs/rde3wx2.pkl", "wb")); print("DONE", round(sum(v[1] for v in R.values())), "cpu secs")
