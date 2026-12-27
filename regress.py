#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
regress : classify's trees, with two changes: columns that predict y
          get more say; each leaf answers with its nearest row's y.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B regress.py [OPTIONS] [COMMANDS]   (read left to right)

OPTIONS:
  -file    csv data           = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits  = 5
  -cuts    bins per x column  = 16
  -voters  how many trees     = 30
  -cap     train rows         = 1000
  -rows    rows sampled per file = 1000
  -dir     many csv files     = ~/gits/moot/optimize
  -jobs    processes, for -moot = 8

COMMANDS:"""
import random
from math import sqrt
import xplain
from classify import binned, distb, forest, perClass
from data import add, adds, clone, disty, mean, med, Num, Tbl
from lib import cli, csv, many, settings, shuffle, xval

the = settings(__doc__)

# -- Learn ----------------------------------------------------------------
def weight(its, at):
  "Correlation ratio, 0..1: how much of y's variance column `at` explains."
  g = {}
  for u, y in its: g[u[at]] = add(g.get(u[at], Num()), y)
  return max(0, 1 - sum(m2 for _, _, m2 in g.values())
                    / (adds(y for _, y in its)[2] + 1e-32))

def regress(tbl, y, rows=None, cap=1000, cuts=16, voters=30):
  "A function: row -> its guessed y."
  z, bins, its = binned(tbl, perClass(rows or tbl.rows, cap), y, cuts)
  w = {at: weight(its, at) + 1e-3 for at in z}; top = max(w.values())
  near = distb([(at, z[at] * sqrt(w[at] / top)) for at in z])
  few = lambda its: random.sample(its, min(16, len(its)))
  leaves = forest(z, its, 16, few, w, voters)
  def guess(row):
    u = bins(row)
    return mean(min(leaf, key=lambda it: near(it[0], u))[1]
                for leaf in leaves(u))
  return guess

# -- Rules: what a numeric y asks of xplain -------------------------------
def order(idx, rows, ys, bs):
  "Attributes, most y-variance explained first."
  w = {}
  for b, num in sorted(xplain.label(idx, rows, ys, Num).items()):
    w[bs[b][0]] = w.get(bs[b][0], 0) + num[2]
  return sorted(w, key=lambda a: w[a])

def backfit(idx, rows, ys, bs, attrs, rounds=3, k=2):
  "Points per bin: fit each attribute to what the rest leave over."
  mu = med(ys); f = {}; pred = [mu] * len(rows)
  byattr = {a: [next((b for b in idx[id(r)] if bs[b][0] == a), None)
                for r in rows] for a in attrs}
  for _ in range(rounds):
    for a in attrs:
      col = byattr[a]; g = {}
      for i, b in enumerate(col):
        if b is not None:
          pred[i] -= f.get(b, 0); g.setdefault(b, []).append(ys[i] - pred[i])
      for b, v in g.items(): f[b] = med(v) * xplain.shrink(len(v), k)
      for i, b in enumerate(col):
        if b is not None: pred[i] += f[b]
  return mu, f

def mids(idx, rows, bs):
  "Each numeric bin's median x value: anchors for interpolation."
  xs = {}
  for r in rows:
    for b in idx[id(r)]:
      if bs[b][1] != bs[b][2]: xs.setdefault(b, []).append(r[bs[b][0]])
  return {b: med(v) for b, v in xs.items()}

def interp(f, mid, bs, r, b):
  "Points for bin b, slid toward the neighbour the row leans to."
  if b not in mid: return f.get(b, 0)
  a = bs[b][0]; v = r[a]; c = mid[b]
  o = b - 1 if v < c else b + 1
  if o not in mid or bs[o][0] != a or o not in f or mid[o] == c:
    return f.get(b, 0)
  t = min(1, max(0, (v - c) / (mid[o] - c)))
  return f.get(b, 0) + t * (f[o] - f.get(b, 0))

def weigh(idx, rows, ys, bs):
  """Points for EVERY bin of every attribute, backfit: a quantity is
  read off a curve, so the whole dose-response matters (collapse it to
  one bin and the gradient is gone).  Cells of bin pairs were tried
  here and cost 18.9 points, losing on 76 of 94 sets."""
  mu, f = backfit(idx, rows, ys, bs, order(idx, rows, ys, bs))
  mid = mids(idx, rows, bs)
  # `w` arrives pruned: interpolate with THOSE weights, so a culled
  # bin neither scores nor drags its neighbour.
  return f, lambda r, w: mu + sum(interp(w, mid, bs, r, b)
                                  for b in idx[id(r)])

def vote(rows, ys, w, matched):
  "No election: the matched points added to the median ARE the answer."
  return lambda r: matched(r, w)

def rules(tbl, y, rows):
  """A function: row -> its guessed y.  Grouped: one additive model is
  one theory for the whole table and cannot bend where the table has
  regimes (+9.3 over no groups).  See xplain.py for the five verbs."""
  cuts = 10 if len(tbl.rows) >= 500 else 5
  return xplain.rules(tbl, rows, y, weigh, vote, cuts, grouped=True)

# -- Tests ----------------------------------------------------------------
def test_weight():
  "Print how much each x column says about distance to the ideal."
  tbl = Tbl(csv(the.file))
  z, _, its = binned(tbl, tbl.rows, lambda r: disty(tbl, r), the.cuts)
  for at in z: print(f"  {weight(its, at):.2f}  {tbl.cols.names[at]}")
  assert all(0 <= weight(its, at) <= 1 for at in z)

def _regress(file):
  "MAE / MAE of guessing the mean, as a percent, on one file."
  random.seed(1)
  tbl = Tbl(csv(file)); tbl = clone(tbl, shuffle(tbl.rows)[:the.rows])
  y = lambda r: disty(tbl, r)
  maes = []
  for train, test in xval(tbl.rows, the.repeats):
    guess = regress(tbl, y, train, the.cap, the.cuts, the.voters)
    mu = mean(map(y, train))
    maes += [mean(abs(guess(r) - y(r)) for r in test)
             / (mean(abs(mu - y(r)) for r in test) + 1e-32)]
  return round(100 * mean(maes))

def test_regress():
  "MAE / MAE(mean), as a percent, on the.file over the.repeats splits."
  print(" ", m := _regress(the.file), the.file)
  assert m < 100

def test_moot():
  "MAE / MAE(mean) of every csv under the.dir, the.jobs at a time."
  maes = many(_regress, the.dir, the.jobs)
  assert maes[len(maes) // 2] < 100

if __name__ == "__main__": cli(the, globals())
