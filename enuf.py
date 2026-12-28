#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
enuf : the protocol around the learners.  The modules (data, groups,
       optimize, classify, regress) hold the algorithm; this file
       holds what is needed to run and judge it: train/test splits,
       label budgets, oracles, and the per-file benchmark drivers.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B enuf.py [OPTIONS] [COMMANDS]    (read left to right)

OPTIONS:
  -file    csv data                  = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits         = 5
  -label   train rows to label       = 45
  -check   test rows to label        = 5
  -cap     train rows per class      = 200
  -rcap    train rows, regression    = 1000
  -rows    rows sampled per file     = 1000
  -test    test rows per split       = 1000
  -dir     many csv files, for -moot = ~/gits/moot/optimize
  -jobs    processes, for -moot      = 8

COMMANDS:"""
import random
import classify, optimize, regress
from classify import perClass
from data import clone, disty, mean, Tbl
from lib import cli, csv, many, settings, shuffle, xval
from stats import auc

the = settings(__doc__)

# -- Score -----------------------------------------------------------------
def win(tbl):
  "A function: row -> 100 if as good as tbl's best row, 0 if average."
  ds = [disty(tbl, r) for r in tbl.rows]
  lo, mu = min(ds), mean(ds)
  return lambda row: 100 * (mu - disty(tbl, row)) / (mu - lo + 1e-32)

def validate(tbl, train, test, maker, score, label=45, check=5):
  "Model from a few train labels; the best of the test rows it ranks top."
  lab = clone(tbl, train[:label])           # all we know about y, so far
  model = maker(lab)
  top = sorted(test, key=lambda r: score(model, r))[:check]  # x only
  lab = clone(tbl, lab.rows + top)          # label those few as well
  return model, min(top, key=lambda r: disty(lab, r))

# -- Run one file ----------------------------------------------------------
def wins(file, repeats=20):
  "Learn a plan on each split; return table, last plan, sorted wins."
  tbl = Tbl(csv(file))
  w = win(tbl)                              # the oracle: sees every y
  maker = lambda lab: optimize.rules(tbl, lab)
  out = []
  for train, test in xval(tbl.rows, repeats):
    g, best = validate(tbl, train, test, maker, lambda g_, r: g_(r),
                       label=the.label, check=the.check)
    out += [round(w(best))]
  return tbl, g.plan, sorted(out)

def _optimize(file):
  "Median win on one file."
  ws = wins(file, the.repeats)[2]
  return ws[len(ws) // 2]

def _classify(file):
  "Mean AUC, as a percent, on one file; None if it names no class."
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  if at is None: return None
  y = lambda r: r[at]; aucs = []
  for train, test in xval(tbl.rows, the.repeats):
    f = classify.rules(tbl,
                       perClass([r for r in train if y(r) != "?"],
                                the.cap, y), y)
    got = [(f(r), y(r)) for r in test[:the.test] if y(r) != "?"]
    if len({k for _, k in got}) < 2: continue
    aucs += [mean(auc([(v.get(c, -1e9), k == c) for v, k in got])
                  for c in {k for _, k in got})]   # one class vs the rest
  return round(100 * mean(aucs)) if aucs else None

def _regress(file):
  "MAE / MAE of guessing the mean, as a percent, on one file."
  random.seed(1)
  tbl = Tbl(csv(file)); tbl = clone(tbl, shuffle(tbl.rows)[:the.rows])
  y = lambda r: disty(tbl, r)
  maes = []
  for train, test in xval(tbl.rows, the.repeats):
    guess = regress.rules(tbl, y, train[:the.rcap])
    mu = mean(map(y, train))
    maes += [mean(abs(guess(r) - y(r)) for r in test)
             / (mean(abs(mu - y(r)) for r in test) + 1e-32)]
  return round(100 * mean(maes))

def main(file="~/gits/moot/optimize/misc/auto93.csv", repeats=20):
  "Show the last plan learned, all the wins, and their median."
  tbl, p, ws = wins(file, repeats)
  optimize.show(tbl, p)
  print("  wins", *ws)
  print("  win", ws[len(ws) // 2])
  return ws[len(ws) // 2]

# -- Tests -------------------------------------------------------------
def test_win():
  "The best row wins 100; the average win is 0."
  tbl = Tbl(csv(the.file))
  ws = sorted(map(win(tbl), tbl.rows))
  print("  wins", *[round(w) for w in ws[::50]])
  assert round(ws[-1]) == 100 and round(mean(ws)) == 0

def test_optimize():
  "Learn a plan on the.file; report wins over the.repeats splits."
  assert main(the.file, repeats=the.repeats) > 0   # beats the mean row

def test_classify():
  "AUC, as a percent, on a classification file."
  f = "~/gits/moot/classify/diabetes.csv"
  print(" ", a := _classify(f), f)
  assert a > 50

def test_regress():
  "MAE / MAE(mean), as a percent, on the.file."
  print(" ", m := _regress(the.file), the.file)
  assert m < 100

def test_moot():
  "Median win of every csv under the.dir, the.jobs files at a time."
  ws = many(_optimize, the.dir, the.jobs)
  assert ws[len(ws) // 2] > 50

if __name__ == "__main__": cli(the, globals())
