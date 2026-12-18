#!/usr/bin/env -S python3 -B
"""rde1delta: ask fewer labels? rde1 asks when d > mid(seen) + z*div(seen).
z=0 is today's rde1. 5x2, 137 sets, same splits as rdetest.py.
Per run: (auc at knee, reached knee?, auc end, protos end, % asked).
usage: python3 -B rde1delta.py      (saves runs/rde1delta.pkl)"""
import random, pickle
from time import time, strftime, localtime
from multiprocessing import Pool
from rdetest import O, cells, path, CAP, TEST, auc
from enuf import data, shuffle
from rde1 import RDE1, add, mid, div, the

ZS = (0, .25, .5, 1, 1.5, 2, 3)

def arm(z):
  class Z(RDE1):
    def odd(i, proto, srow):
      d, old = i.dist(proto, srow), proto.seen
      proto.seen = add(old, d)
      return old[0] < 2 or d > mid(old) + z * div(old)
  Z.__name__ = f"z{z}"; return Z
ARMS = [arm(z) for z in ZS]

def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  out = {A.__name__: [] for A in ARMS}
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      random.seed(rep*2 + k + 1); tr, te = shuffle(p[1-k::2]), p[k::2]
      if len({r[at] for r in te[:TEST]}) < 2: continue
      for A in ARMS:
        m, kn, was = A(t.cols.names), None, 0
        m.at = m.cols.klass
        for r in tr:
          m.add(r); n = m.asked()
          if n == O[s].k != was: kn = auc(m, te)
          was = n
        e = auc(m, te)
        out[A.__name__] += [(kn if kn is not None else e, kn is not None, e, len(m.protos), 100 * m.asked() / len(tr))]
  return s, out

if __name__ == "__main__":
  todo = sorted(O, key=lambda s: -cells(s)); W = {s: cells(s) for s in todo}
  tot, done, R, t0, last = sum(W.values()), 0, {}, time(), 0
  with Pool(8) as p:
    for s, v in p.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]
      if time() - last > 110 or len(R) == len(todo):
        last = time(); eta = t0 + (time() - t0) * tot / done
        print(f"{strftime('%H:%M')} eta {strftime('%H:%M', localtime(eta))} ({len(R)}/{len(todo)})", flush=True)
  pickle.dump(R, open("runs/rde1delta.pkl", "wb")); print("DONE")
