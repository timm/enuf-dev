#!/usr/bin/env -S python3 -B
"""rde2test: rde1 v rde2 as RDR streams (guess each row, then maybe learn).
137 sets, 5 shuffled orders, rows capped as in rdrauc.py.
Per run: (prequential auc, % asked, items, dist calls per row, cpu secs).
usage: python3 -B rde2test.py      (saves runs/rde2.pkl)"""
import random, pickle
from time import time, process_time, strftime, localtime
from multiprocessing import Pool
from rdetest import O, cells
from rdrauc import path, CAP
from enuf import the, data, shuffle
from tree import aucs
import rde1, rde2

def score(got, ks):
  ks = sorted(ks, key=str)
  return aucs([(ks.index(y) if y in ks else -1, [v.get(k, 0) for k in ks]) for y, v in got])

def one_rde1(names, rows, at):
  m, got = rde1.RDE1(names), []
  for r in rows: got += [(r[at], m.votes(r) if m.protos else {})]; m.add(r)
  return score(got, m.ks), 100 * m.asked() / len(rows), len(m.protos), None

class Count(rde2.RDE2):                 # rde2, counting distance calls
  calls = 0
  def dist(i, srow, item): i.calls += len(item.egs); return super().dist(srow, item)
class Classic(Count):                   # classic RDR: the oracle sees every row
  def ask(i, steps): return True

def one_rde2(names, rows, at, always=False, **kw):
  old = dict(rde2.the.__dict__); rde2.the.__dict__.update(kw)
  try:
    m = (Classic if always else Count)(names)
    got = [(r[at], m.add(r)) for r in rows]
  finally: rde2.the.__dict__.clear(); rde2.the.__dict__.update(old)
  return score(got, m.ks), 100 * m.asked() / len(rows), len(m.leaves()), m.calls / len(rows)

ARMS = {"rde1": one_rde1,
        "rde2": lambda *x: one_rde2(*x),
        "classic": lambda *x: one_rde2(*x, always=True)}

def one(s):
  t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  random.seed(the.seed); rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  out = {a: [] for a in ARMS}
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for a, f in ARMS.items():
      c = process_time(); r = f(t.cols.names, p, at); out[a] += [(*r, process_time() - c)]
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
  pickle.dump(R, open("runs/rde2.pkl", "wb")); print("DONE")
