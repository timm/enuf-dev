#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rdr2 : rdr1, but active. Only asks for a label when a row looks odd.
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rdr2.py file.csv ...     (classify sets; klass = "!")
import sys, random
from rdr1 import (Rdr1, Leaf, leaf, leaves, learn, bins, empty, gap,
                  weight, the, data, add, mid, mean, trainTest)

class Rdr2(Rdr1):
  def __init__(i, tbl, odd=None):
    super().__init__(tbl)
    i.asked, i.w, i.odd = 0, {}, odd or i.far

  # Far = further from the leaf's centroid than that leaf's usual row.
  # Needs no labels. New leaves ask until they have seen two rows.
  def far(i, u):
    n = leaf(i.root, u)
    d = (sum(w * gap(n.cols[at], u[at]) for at, w in i.w.items()) /
         sum(i.w.values()))
    old = vars(n).get("dist", (0, 0, 0)); n.dist = add(old, d)
    return old[0] < 2 or d > mid(old)

  def add(i, row):                          # bins learn from every row
    i.cols = {at: add(c, row[at]) for at, c in i.cols.items()}
    u = bins(i.cols, row)
    if not i.root or i.odd(u): i.label(u, row[i.at])

  def label(i, u, k):                       # the only use of the klass
    i.asked += 1
    old = i.klasses.get(k) or empty(i.cols)
    i.all = {at: add(c, u[at]) for at, c in i.all.items()}
    i.klasses[k] = {at: add(c, u[at]) for at, c in old.items()}
    if i.root: learn(i, u, k)
    else: i.root = Leaf(k, u, i.cols)
    i.w = {at: weight(c, [b[at] for b in i.klasses.values()])
           for at, c in i.all.items()}

def main(files):
  for f in files:
    random.seed(the.seed); t = data(f); acc, size, ask = [], [], []
    for _ in range(20):
      train, test = trainTest(t.rows); m = Rdr2(t)
      for r in train: m.add(r)
      acc  += [mean(m.guess(r) == r[m.at] for r in test)]
      size += [leaves(m.root)]; ask += [m.asked / len(train)]
    print(f"rdr2 {100*mean(acc):3.0f}  leaves {mean(size):4.0f}  asked "
          f"{100*mean(ask):3.0f}%  {f.split('/')[-1]}")

if __name__ == "__main__": main(sys.argv[1:])
