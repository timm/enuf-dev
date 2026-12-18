#!/usr/bin/env -S python3 -B
"""rde2curve: the anytime curve. Streaming AUC in 10 windows along each run
(guess each row, then maybe learn), plus labels asked by the end of each.
Same streams as rde2test.py. Arms: see ARMS.
usage: python3 -B rde2curve.py [out.pkl]     (default runs/rde2curve.pkl)"""
import sys, random, pickle
from time import process_time
from multiprocessing import Pool
from rdetest import O, cells
from rdrauc import path, CAP
from enuf import the, data, shuffle
from tree import aucs
import rde1, rde2

def run1(names, rows, at):                       # -> [(truth, votes, asked so far)]
  m, got = rde1.RDE1(names), []
  for r in rows: v = m.votes(r) if m.protos else {}; m.add(r); got += [(r[at], v, m.asked())]
  return got, m.ks
def run2(names, rows, at, A=rde2.RDE2):
  m, got = A(names), []
  for r in rows: v = m.add(r); got += [(r[at], v, m.asked())]
  return got, m.ks
def run1half(names, rows, at):                   # rde1 with rde2's prior (more=.5)
  old = rde1.the.more; rde1.the.more = .5
  try: return run1(names, rows, at)
  finally: rde1.the.more = old
ARMS = dict(rde1=run1, rde1more5=run1half, rde2=run2)
W = 10

def one(s):
  t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  random.seed(the.seed); rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  out = {a: [] for a in ARMS}
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for a, f in ARMS.items():
      c = process_time(); got, ks = f(t.cols.names, p, at); secs = process_time() - c
      ks = sorted(ks, key=str); n = len(got)
      sc = lambda g: aucs([(ks.index(y) if y in ks else -1, [v.get(k, 0) for k in ks]) for y, v, _ in g]) if g else None
      cuts = [got[n * j // W: n * (j + 1) // W] for j in range(W)]
      out[a] += [dict(all=sc(got), win=[sc(g) for g in cuts], asked=[100 * g[-1][2] / n if g else None for g in cuts], secs=secs)]
  return s, out

if __name__ == "__main__":
  with Pool(8) as p: R = dict(p.imap_unordered(one, sorted(O, key=lambda s: -cells(s)), chunksize=1))
  pickle.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "runs/rde2curve.pkl", "wb")); print("DONE")
