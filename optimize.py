#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
optimize : label a few random rows, find the x ranges where good rows
           live, then say what to change to get there.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B optimize.py [OPTIONS] [COMMANDS] (read left to right)

OPTIONS:
  -file    csv data  = ~/gits/moot/optimize/misc/auto93.csv
  -bins    bins per numeric column = 5
  -eps     keep bins this strong   = 0.1
  -most    bins in a model, at most = 12

COMMANDS:"""
import groups
from data import disty, mean, med, Tbl, within, xbins
from lib import cli, csv, settings

the = settings(__doc__)

# -- Learn ----------------------------------------------------------------
def weigh(rows, ys, bs, idx):
  """Per bin, the summed (disty - mean) of its rows; negative marks
  better than average.  Then two cuts the task forces: a plan can
  write only one value per attribute, so keep each attribute's best
  bin; and a plan only moves toward the good, so keep the negatives."""
  mu = mean(ys); w = {}
  for r, d in zip(rows, ys):
    for b in idx[id(r)]: w[b] = w.get(b, 0) + d - mu
  best = {}
  for b, v in w.items():
    a = bs[b][0]
    if v < 0 and (a not in best or v < w[best[a]]): best[a] = b
  return ({bs[b]: w[b] for b in best.values()},
          lambda r: (bs[b] for b in idx[id(r)]))

def vote(w, matched, rows, ys):
  """A row scores the summed weight of the pruned bins it matches;
  lower is better.  And the pruned weights ARE the plan: each
  surviving bin names an attribute and the range to set it to."""
  w = dict(sorted(w.items(), key=lambda z: z[1])[:the.most])
  def f(r): return sum(w.get(b, 0) for b in matched(r))
  f.plan = sorted(w.items(), key=lambda z: z[1])
  return f

def rules(tbl, lab):
  "row -> score (lower is better); .plan = the bins worth moving to."
  return groups.enuf(tbl, lab.rows, lambda r: disty(lab, r),
                      weigh, vote, cuts=the.bins, eps=the.eps)

def changes(plan, tbl, row):
  "`row`, moved into any planned bin it is not already in."
  new = row[:]
  for (at, lo, hi), _ in plan:
    if not within(new[at], lo, hi):
      vs = [r[at] for r in tbl.rows if within(r[at], lo, hi)]
      new[at] = lo if lo == hi else (med(vs) if vs else lo)
  return new

# -- Main -----------------------------------------------------------------
def show(tbl, plan):
  "Print each bin's weight, column name and range."
  for (at, lo, hi), w in plan:
    what = lo if lo == hi else f"{lo} .. {hi}"
    print(f"  {w:6.2f}  {tbl.cols.names[at]:>10} : {what}")

# -- Tests ----------------------------------------------------------------
def test_xbins():
  "Print each x bin; check every known value sits in just one of them."
  tbl = Tbl(csv(the.file)); bins = list(xbins(tbl, the.bins))
  show(tbl, [(bin, 0) for bin in bins])
  for row in tbl.rows:
    for at in tbl.cols.x:
      n = sum(within(row[at], lo, hi) for a, lo, hi in bins if a == at)
      assert n == (row[at] != "?")

def test_plan():
  "The plan, if we could label every row: one bin per attribute, all good."
  tbl = Tbl(csv(the.file))
  p = rules(tbl, tbl).plan
  show(tbl, p)
  assert p[0][1] < 0                        # the best bin beats the mean row
  assert len({b[0] for b, _ in p}) == len(p)    # one bin per attribute
  assert len(p) <= the.most

def test_changes():
  "A planned row differs from the old one only in the planned columns."
  tbl = Tbl(csv(the.file))
  p = rules(tbl, tbl).plan
  ats = {b[0] for b, _ in p}
  for row in tbl.rows[:20]:
    new = changes(p, tbl, row)
    assert all(a == b for i, (a, b) in enumerate(zip(row, new)) if i not in ats)

if __name__ == "__main__": cli(the, globals())
