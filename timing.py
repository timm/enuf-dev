#!/usr/bin/env -S python3 -B
"""timing: CPU seconds to train and predict, 1x2 (one shuffle, two folds),
for enuf, rde, rde1 and rde1 + cap (2*sqrt rows seen), all 137 sets.
usage: python3 -B timing.py     (saves runs/timing.pkl)"""
import random, pickle
from time import time, process_time as now, strftime, localtime
from multiprocessing import Pool
from rdetest import O, path, cells, CAP
from rdrauc import enufVotes
from enuf import the, data, shuffle
import rde, rde1, rde1grow
ARMS = dict(rde=rde.RDE, rde1=rde1.RDE1, cap=rde1grow.Cap)
def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  out = {k: [0, 0, 0] for k in ("enuf", *ARMS)}      # train, predict, protos
  for tr, te in ((rows[0::2], rows[1::2]), (rows[1::2], rows[0::2])):
    the.cuts = 16; random.seed(1); a = now(); v = enufVotes(t, tr); b = now()
    for r in te: v(r)
    out["enuf"][0] += b - a; out["enuf"][1] += now() - b
    for k, A in ARMS.items():
      a = now(); m = A(t.cols.names)
      for r in tr: m.add(r)
      b = now()
      for r in te: m.votes(r)
      out[k][0] += b - a; out[k][1] += now() - b; out[k][2] += len(m.protos) / 2
  return s, dict(rows=len(rows), cols=len(t.cols.x), **out)
if __name__ == "__main__":
  todo = sorted(O, key=lambda s: -cells(s)); W = {s: cells(s) for s in todo}
  tot, done, R, t0, last = sum(W.values()), 0, {}, time(), 0
  with Pool(8) as p:
    for s, v in p.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]
      if time() - last > 110 or len(R) == len(todo):
        last = time(); eta = t0 + (time() - t0) * tot / done
        print(f"{strftime('%H:%M')} eta {strftime('%H:%M', localtime(eta))} ({len(R)}/{len(todo)})", flush=True)
  pickle.dump(R, open("runs/timing2.pkl", "wb")); print("DONE")
