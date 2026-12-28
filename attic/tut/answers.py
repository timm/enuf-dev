#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# answers.py : worked solutions to the exercises in docs/enuf-tut.html.
# Try the lesson first. Then: python3 -B tut/answers.py --leak
import os, sys                 # the old enuf.py lives one level up
sys.path.insert(0, os.path.dirname(os.path.dirname(
  os.path.abspath(__file__))))
from enuf0 import *

def test_goals():
  "L1. A goal's direction lives in one character of its name."
  t = data()
  names = t.cols.names[:]                 # flip Mpg+ to Mpg-
  names[-1] = "Mpg-"
  flipped = Tbl([names] + t.rows)
  for tbl, lab in [(t, "Mpg+ (maximize)"), (flipped, "Mpg- (minimize)")]:
    best = min(tbl.rows, key=lambda r: disty(tbl, r))
    print(f"{lab:16} best row has mpg = {best[-1]}")

def test_welford():
  "L2. Welford is exact, and one outlier swamps a spread."
  for xs in [[1,2,3,4,5], [1,2,3,4,500]]:
    num = adds(xs)
    print(f"{str(xs):18} mid={mid(num):7.2f}  div={div(num):7.2f}")
  print("norm clamps at 3 sd, so the 500 cannot drag every distance")

def test_leak():
  "L3. The leak: summaries built from rows you did not pay for."
  t = data()
  lab = acquire(t, trainTest(t.rows, the.testRatio)[0])
  def top4(scope):
    tt = clone(t, scope); y = lambda r: disty(tt, r)
    L = sorted(lab, key=y); n = int(sqrt(len(L)))
    xb = {at: borders(tt.cols.all[at], [r[at] for r in L], the.bins)
          for at in tt.cols.x}
    return [(t.cols.names[at], v)
            for _, at, v in gains(L[:n], L[n:], y, xb)[:4]]
  honest, leaky = top4(lab), top4(t.rows)
  print("from labels only:", honest)
  print("from whole table:", leaky)
  print("rules in common :", len(set(honest) & set(leaky)), "of 4")

def test_mink():
  "L4. p trades 'balanced' against 'no goal left behind'."
  t = data()
  for p in [1, 2, 4]:
    the.p = p
    best = min(t.rows, key=lambda r: disty(t, r))
    print(f"p={p}  best={best}  disty={disty(t, best):.3f}")
  the.p = 2

def test_bins():
  "L5. Too few bins cannot advise; too many advise from one row."
  t = data()
  train, _ = trainTest(t.rows, the.testRatio)
  lab = acquire(t, train)
  for b in [2, 5, 10, 20]:
    the.bins = b
    rules, _ = planner(t, lab)
    s, at, v = rules[0]
    print(f"bins={b:3}  {len(rules):3} rules  top: "
          f"{t.cols.names[at]} = {v} ({s:.2f})")
  the.bins = 5

def test_voters():
  "L6. One tree is poor; thirty average away each other's mistakes."
  t = data("~/gits/moot/classify/iris.csv")
  at = t.cols.klass
  for v in [1, 5, 10, 30]:
    the.voters = v
    accs = []
    for s in range(3):
      random.seed(the.seed + s)
      train, test = trainTest(t.rows, the.testRatio)
      g = classify(t, rows=train)
      accs += [mean(g(r) == r[at] for r in test)]
    print(f"voters={v:3}  nn={mean(accs):.3f}")
  the.voters = 30
  print("1nn gets 0.942 here: the vote passes it by 30 trees")

def test_budget():
  "L7. Cheap budgets find a rule, but not always the same rule."
  t = data()
  for b in [10, 20, 45, 100]:
    the.budget = b
    random.seed(the.seed)
    train, _ = trainTest(t.rows, the.testRatio)
    rules, _ = planner(t, acquire(t, train))
    s, at, v = rules[0]
    print(f"budget={b:4}  top rule: {t.cols.names[at]} = {v}  ({s:.2f})")
  the.budget = 45

if __name__ == "__main__": cli(globals())
