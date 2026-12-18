#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rdr1 : rdr0 + top-7 symbols, ties by support, class-separation weights.
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rdr1.py file.csv ...     (classify sets; klass = "!")
import sys, random, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent
                       / "enuf"))
from enuf import o, the, data, add, mid, norm, mean, trainTest

BINS = 8

# Incremental bins: numbers squash to 0..BINS-1 via the column's mean and
# sd so far; symbols keep the BINS-1 most frequent, the rest are "other".
def bin1(c, v):
  if v == "?": return v
  if type(c) is not dict: return int(BINS * norm(c, v))
  return v if v in sorted(c, key=c.get, reverse=True)[:BINS-1] else "other"

def bins(cols, row): return {at: bin1(c, row[at]) for at, c in cols.items()}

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

# How much of a column's spread goes away once we know the klass? 0..1
def spread(c):                              # nums: m2. syms: n * gini
  if type(c) is not dict: return c[2]
  n = sum(c.values())
  return n - sum(x*x for x in c.values()) / n if n else 0

def weight(tot, klasses):                   # .01 so weights are never 0
  t = spread(tot)
  return .01 + (max(0, 1 - sum(map(spread, klasses)) / t)
                if t > 1e-9 else 0)

def passes(test, u):
  at, v, old = test
  if u[at] == "?": return False
  return u[at] == v if old is None else abs(u[at]-v) < abs(u[at]-old)

def leaf(n, u): # ?? fold into Rdr1.guess.
  while n.test: n = n.yes if passes(n.test, u) else n.no
  return n

# Wrong? Split the leaf on the column where the new case is furthest from
# the old centroid (weighted; ties go to the symbol seen most often).
# yes = nearer the new case; no = the old leaf.
def learn(m, u, klass): # ?? is this a leaf method?
  def score(at):
    c = m.cols[at]
    return (gap(n.cols[at], u[at]) *
              weight(m.all[at], [k[at] for k in m.klasses.values()]),
            c.get(u[at], 0) if type(c) is dict else 0)
  n = leaf(m.root, u)
  if n.klass == klass:
    n.cols = {at: add(c, u[at]) for at, c in n.cols.items()}
  else:
    at = max(u, key=score)
    if gap(n.cols[at], u[at]) > 0:
      old = None if type(n.cols[at]) is dict else mid(n.cols[at])
      n.no, n.yes = o(**vars(n)), Leaf(klass, u, n.cols)
      n.test = at, u[at], old

class Rdr1:
  def __init__(i, tbl):
    i.at, i.root, i.size = tbl.cols.klass, None, 0
    i.cols = empty({at: tbl.cols.all[at] for at in tbl.cols.x})
    i.all, i.klasses = empty(i.cols), {}    # binned: all rows; per klass
  def add(i, row):
    i.cols = {at: add(c, row[at]) for at, c in i.cols.items()}
    u, k = bins(i.cols, row), row[i.at]
    old = i.klasses.get(k) or empty(i.cols)
    i.all = {at: add(c, u[at]) for at, c in i.all.items()}
    i.klasses[k] = {at: add(c, u[at]) for at, c in old.items()}
    if i.root: learn(i, u, k)
    else: i.root = Leaf(k, u, i.cols)
  def guess(i, row): return leaf(i.root, bins(i.cols, row)).klass

def leaves(n): return leaves(n.yes) + leaves(n.no) if n.test else 1

def main(files):
  for f in files:
    random.seed(the.seed); t = data(f); acc, size = [], []
    for _ in range(20):
      train, test = trainTest(t.rows); m = Rdr1(t)
      for r in train: m.add(r)
      acc += [mean(m.guess(r) == r[m.at] for r in test)]
      size += [leaves(m.root)]
    print(f"rdr1 {100*mean(acc):3.0f}  leaves {mean(size):4.0f}  "
          f"{f.split('/')[-1]}")

if __name__ == "__main__": main(sys.argv[1:])
