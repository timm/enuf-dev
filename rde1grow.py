#!/usr/bin/env -S python3 -B
"""rde1grow: can rde1 add fewer prototypes as rows grow? 5x2, 137 sets.
 Far : add a prototype only if wrong AND further than its usual distance
 Cap : at most 2*sqrt(rows seen) prototypes
usage: python3 -B rde1grow.py      (saves runs/rde1grow.pkl)"""
import random, pickle
from time import time, strftime, localtime
from multiprocessing import Pool
import rdetest
from rdetest import O, cells
from rde1 import RDE1, o, Num, add, mid, the

class Far(RDE1):
  def label(i, row, q, p):
    k = row[i.cols.klass]
    if p and p.klass != k and i.dist(p, q) <= mid(p.seen):
      add(i.ks, k); add(p.ks, k); return
    super().label(row, q, p)

class Cap(RDE1):
  def add(i, row): i.n = getattr(i, "n", 0) + 1; super().add(row)
  def label(i, row, q, p):
    k = row[i.cols.klass]
    if p and p.klass != k and len(i.protos) >= 2 * i.n ** .5:
      add(i.ks, k); add(p.ks, k); return
    super().label(row, q, p)

def one(s): t0 = time(); s, out = rdetest.one((s, (RDE1, Far, Cap))); return s, out, time() - t0

if __name__ == "__main__":
  todo = sorted(O, key=lambda s: -cells(s)); W = {s: cells(s) for s in todo}
  tot, done, R, t0, last = sum(W.values()), 0, {}, time(), 0
  with Pool(8) as p:
    for s, v, secs in p.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]
      if time() - last > 110 or len(R) == len(todo):
        last = time(); eta = t0 + (time() - t0) * tot / done
        print(f"{strftime('%H:%M')} eta {strftime('%H:%M', localtime(eta))} ({len(R)}/{len(todo)})", flush=True)
  pickle.dump(R, open("runs/rde1grow.pkl", "wb")); print("DONE")
