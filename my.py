#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# my.py : a scratchpad for enuf. Copy any `test_x` out of enuf.py,
# paste it here, change one line, and run it. Your copy wins: the
# tests here are found before the ones in enuf.
#   python3 -B my.py --mine                 # run test_mine, below
#   python3 -B my.py --budget 20 --mine     # same, with 20 labels
#   python3 -B my.py --file some.csv --rows # any -key or --key sets `the`
import sys, random
from enuf import *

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

if __name__ == "__main__": cli(sys.argv[1:], globals())
