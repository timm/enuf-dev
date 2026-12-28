#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# my.py : a scratchpad for enuf. Copy any `test_x` out of enuf.py,
# paste it here, change one line, and run it. Your copy wins: the
# tests here are found before the ones in enuf.
#   python3 -B tut/my.py --mine                 # run test_mine, below
#   python3 -B tut/my.py --budget 20 --mine     # same, with 20 labels
#   python3 -B tut/my.py --file some.csv --rows # any -key or --key sets `the`
#   python3 -B tut/my.py --file x.csv --voters 3 --acc   # flags compose
import os, sys                 # the old enuf.py lives one level up
sys.path.insert(0, os.path.dirname(os.path.dirname(
  os.path.abspath(__file__))))
from enuf0 import *

def test_rows():
  "The smallest thing that works: load a table, say what is in it."
  t = data()
  print(len(t.rows), "rows,", len(t.cols.x), "x columns,",
        len(t.cols.y), "goals")

def test_mine():
  "Copy a test_x from enuf.py over this one, then change something."
  t = data()
  train, test = trainTest(t.rows, the.testRatio)
  rules, plan = planner(t, acquire(t, train))
  for s, at, v in rules[:5]:
    print(f"{s:8.2f} {t.cols.names[at]} = {v}")

def test_num():
  "Summarize five numbers, then the same five with an outlier."
  for xs in [[1,2,3,4,5], [1,2,3,4,500]]:
    num = adds(xs)
    print(f"{str(xs):18} mid={mid(num):7.2f}  div={div(num):7.2f}")

def test_acc():
  "nn(voters) vs 1nn, on whatever --file says. Needs a `!` column."
  t = data(); at = t.cols.klass
  many, one = [], []
  for s in range(3):
    random.seed(the.seed + s)
    train, test = trainTest(t.rows, the.testRatio)
    g = classify(t, rows=train)
    nn1 = lambda r: min(train, key=lambda q: distx(t, r, q))[at]
    many += [mean(g(r) == r[at] for r in test)]
    one  += [mean(nn1(r) == r[at] for r in test)]
  print(f"voters={the.voters:3}  nn={mean(many):.3f}  1nn={mean(one):.3f}"
        f"   {the.file.split('/')[-1]}")

if __name__ == "__main__": cli(globals())
