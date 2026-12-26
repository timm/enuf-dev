#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""probe.py: learning curve for enuf forest on the big sets.

Protocol question: does any train cap hurt the local arms?  On every
set whose 50% train half holds at least 4000 rows, train on N in
{250,500,1000,2000,4000} rows (same 5x2 folds, test = 1000 random)
and watch where the score goes flat.  The learner is handed N rows
and uses them all (no inner per-class cap): the harness owns N here.

Usage: pypy3 etc/exp/probe.py >> etc/exp/out96/probe.out
"""
import glob, os, random, sys, time
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from classify import classify
from data import disty, mean, Tbl
from lib import csv, xval
from regress import regress
from stats import auc

NS = (250, 500, 1000, 2000, 4000)
BIG = 10**9                               # inner cap off: use all N rows

def regScore(tbl, y, train, test, n):
  guess = regress(tbl, y, random.sample(train, n), BIG)
  base = mean(y(r) for r in train)
  got = [(guess(r), y(r)) for r in test]
  mae = mean(abs(g - w) for g, w in got)
  mb = mean(abs(base - w) for _, w in got)
  return 100 * (1 - mae / (mb + 1e-32))

def claScore(tbl, at, train, test, n):
  votes = classify(tbl, random.sample(train, n), None, BIG)
  got = [(votes(r), r[at]) for r in test if r[at] != "?"]
  return 100 * mean(auc([(v.get(c, 0), k == c) for v, k in got])
                    for c in {k for _, k in got})

def one(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  cla = at is not None and type(tbl.cols.all[at]) is dict
  if not cla:
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and at is None: return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
  out = {n: [] for n in NS}
  for train, test in xval(tbl.rows):
    test = random.sample(test, min(1000, len(test)))
    for n in NS:
      out[n] += [claScore(tbl, at, train, test, n) if cla else
                 regScore(tbl, y, train, test, n)]
  return {n: round(mean(v)) for n, v in out.items()}

if __name__ == "__main__":
  files = sorted(f for d in ("regression", "optimize/config", "classify")
                 for f in glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv"))
                 if (sum(1 for _ in open(f)) - 1) // 2 >= 4000)
  print("# set kind " + " ".join(f"n{n}" for n in NS), flush=True)
  for f in files:
    t0 = time.time()
    random.seed(1)
    v = one(f)
    if v:
      kind = f.split("moot/")[1].split("/")[0][:3]
      print(os.path.basename(f)[:-4], kind,
            *[v[n] for n in NS], f"{time.time()-t0:.0f}s", flush=True)
