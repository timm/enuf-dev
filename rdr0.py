#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rdr0 : the simplest ripple-down rules. Stores no rows, only summaries.
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rdr0.py file.csv ...     (classify sets; klass = "!")
import sys, random, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent
                       / "enuf"))
from enuf import o, the, data, add, mid, norm, mean, trainTest

BINS = 8

# Incremental bins: numbers squash to 0..BINS-1 via the column's mean and
# sd so far; symbols are their own bins.
def bins(cols, row):
  return {at: row[at] if type(c) is dict or row[at] == "?" else
              int(BINS * norm(c, row[at])) for at, c in cols.items()}

# A leaf is a klass plus one summary per column of the cases it got right.
def empty(cols):
  return {at: {} if type(c) is dict else (0, 0, 0) for at, c in cols.items()}

def Leaf(klass, u, cols):
  return o(test=None, klass=klass,
           cols={at: add(c, u[at]) for at, c in empty(cols).items()})

# How far is v from a leaf's centroid? 0..1 (0 if either is unknown)
def gap(col, v):
  if v == "?" or col in ({}, (0, 0, 0)): return 0
  if type(col) is dict: return 1 - col.get(v, 0) / sum(col.values())
  return abs(v - mid(col)) / BINS

def passes(test, u):
  at, v, old = test
  if u[at] == "?": return False
  return u[at] == v if old is None else abs(u[at]-v) < abs(u[at]-old)

def leaf(n, u): # ?? fold into Rdr0.guess.
  while n.test: n = n.yes if passes(n.test, u) else n.no
  return n

# Wrong? Split the leaf on the column where the new case is furthest from
# the old centroid. yes = nearer the new case; no = the old leaf.
def learn(root, u, klass): # ?? is this a leaf method?
  n = leaf(root, u)
  if n.klass == klass:
    n.cols = {at: add(c, u[at]) for at, c in n.cols.items()}
  else:
    at = max(u, key=lambda at: gap(n.cols[at], u[at]))
    if gap(n.cols[at], u[at]) > 0:
      old = None if type(n.cols[at]) is dict else mid(n.cols[at])
      n.no, n.yes = o(**vars(n)), Leaf(klass, u, n.cols)
      n.test = at, u[at], old

class Rdr0:
  def __init__(i, tbl):
    i.at, i.root, i.size = tbl.cols.klass, None, 0
    i.cols = empty({at: tbl.cols.all[at] for at in tbl.cols.x})
  def add(i, row):
    i.cols = {at: add(c, row[at]) for at, c in i.cols.items()}
    u = bins(i.cols, row)
    if i.root: learn(i.root, u, row[i.at])
    else: i.root = Leaf(row[i.at], u, i.cols)
  def guess(i, row): return leaf(i.root, bins(i.cols, row)).klass

def leaves(n): return leaves(n.yes) + leaves(n.no) if n.test else 1

def main(files):
  for f in files:
    random.seed(the.seed); t = data(f); acc, size = [], []
    for _ in range(20):
      train, test = trainTest(t.rows); m = Rdr0(t)
      for r in train: m.add(r)
      acc += [mean(m.guess(r) == r[m.at] for r in test)]
      size += [leaves(m.root)]
    print(f"rdr0 {100*mean(acc):3.0f}  leaves {mean(size):4.0f}  "
          f"{f.split('/')[-1]}")

if __name__ == "__main__": main(sys.argv[1:])
