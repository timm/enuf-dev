#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
optimize : label a few random rows, find the x ranges where good rows
           live, then say what to change to get there.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B optimize.py [OPTIONS] [COMMANDS] (read left to right)

OPTIONS:
  -file    csv data  = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits       = 5
  -bins    bins per numeric column = 5
  -eps     keep bins this strong   = 0.1
  -most    bins in a model, at most = 12
  -label   train rows to label     = 45
  -check   test rows to label      = 5
  -dir     many csv files, for -moot = ~/gits/moot/optimize
  -jobs    processes, for -moot    = 8

COMMANDS:"""
from data import clone, disty, index, mean, med, Tbl, within, xbins
from lib import cli, csv, many, settings, xval

the = settings(__doc__)

# -- Score ----------------------------------------------------------------
# What a run is marked against, and how a run is run.  Neither is a
# data model: both know about budgets and held-out rows, so they live
# with the task that spends them.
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

# -- Learn ----------------------------------------------------------------
def weigh(bins, tbl, at_=None):
  """Per bin, the summed (d2h - mean) of its rows.  Lower is better.
  `at_` is data.index's row -> its bins; without it, fall back to
  asking every bin about every row, which is what index replaces."""
  w = {b: 0 for b in bins}
  ds = [(disty(tbl, r), r) for r in tbl.rows]
  mu = mean(d for d, _ in ds)
  for d, row in ds:
    if at_:
      for b in at_(row): w[b] += d - mu
    else:
      for at, lo, hi in w:
        if within(row[at], lo, hi): w[(at, lo, hi)] += d - mu
  return w

def plan(bins, tbl, eps=.1, most=12, at_=None):
  """The bins worth moving to.  Only one value per attribute can be
  written, so a second bin of the same attribute is not a second rule,
  it is the first one contradicted: keep each attribute's best bin and
  drop the rest.  Then keep what is at least `eps` of the strongest --
  a model that sizes itself, where a fixed top-k cannot."""
  out, seen, big = [], set(), None
  for b, v in sorted(weigh(bins, tbl, at_).items(), key=lambda z: z[1]):
    if v >= 0 or len(out) >= most: break       # sorted: the rest are worse
    if b[0] in seen: continue                  # this attribute already spoke
    big = big or -v                            # the first survivor is the max
    if -v < eps * big: break
    seen.add(b[0]); out += [(b, v)]
  return out

def changes(plan, tbl, row):
  "`row`, moved into any planned bin it is not already in."
  new = row[:]
  for (at, lo, hi), _ in plan:
    if not within(new[at], lo, hi):
      vs = [r[at] for r in tbl.rows if within(r[at], lo, hi)]
      new[at] = lo if lo == hi else (med(vs) if vs else lo)
  return new

def score(plan, row):
  "Sum of the weights of the planned bins `row` is in; lower is better."
  return sum(w for (at, lo, hi), w in plan if within(row[at], lo, hi))

# -- Main -----------------------------------------------------------------
def show(tbl, plan):
  "Print each bin's weight, column name and range."
  for (at, lo, hi), w in plan:
    what = lo if lo == hi else f"{lo} .. {hi}"
    print(f"  {w:6.2f}  {tbl.cols.names[at]:>10} : {what}")

def wins(file, repeats=20):
  "Bin once; learn on each split; return table, last plan, sorted wins."
  tbl = Tbl(csv(file))
  all, at_ = index(tbl, the.bins)         # x values only: no labels used
  idx = {id(r): [all[i] for i in at_(r)] for r in tbl.rows}   # once, for
  w = win(tbl)                            # the oracle: sees every y
  maker = lambda lab: plan(all, lab, the.eps, the.most,       # all splits
                           lambda r: idx[id(r)])
  out = []
  for train, test in xval(tbl.rows, repeats):
    p, best = validate(tbl, train, test, maker, score,
                       label=the.label, check=the.check)
    out += [round(w(best))]
  return tbl, p, sorted(out)

def _optimize(file):
  "Median win on one file."
  ws = wins(file, the.repeats)[2]
  return ws[len(ws) // 2]

def main(file="~/gits/moot/optimize/misc/auto93.csv", repeats=20):
  "Show the last plan learned, all the wins, and their median."
  tbl, p, ws = wins(file, repeats)
  show(tbl, p)
  print("  wins", *ws)
  print("  win", ws[len(ws) // 2])
  return ws[len(ws) // 2]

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
  p = plan(xbins(tbl, the.bins), tbl, the.eps, the.most)
  show(tbl, p)
  assert p[0][1] < 0                        # the best bin beats the mean row
  assert len({b[0] for b, _ in p}) == len(p)    # one bin per attribute
  assert len(p) <= the.most

def test_changes():
  "A planned row differs from the old one only in the planned columns."
  tbl = Tbl(csv(the.file))
  p = plan(xbins(tbl, the.bins), tbl, the.eps, the.most)
  ats = {b[0] for b, _ in p}
  for row in tbl.rows[:20]:
    new = changes(p, tbl, row)
    assert all(a == b for i, (a, b) in enumerate(zip(row, new)) if i not in ats)

def test_win():
  "The best row wins 100; the average win is 0."
  tbl = Tbl(csv(the.file))
  wins = sorted(map(win(tbl), tbl.rows))
  print("  wins", *[round(w) for w in wins[::50]])
  assert round(wins[-1]) == 100 and round(mean(wins)) == 0

def test_main():
  "Learn a plan on the.file; report wins over the.repeats splits."
  assert main(the.file, repeats=the.repeats) > 0   # beats the mean row

def test_moot():
  "Median win of every csv under the.dir, the.jobs files at a time."
  ws = many(_optimize, the.dir, the.jobs)
  assert ws[len(ws) // 2] > 50

if __name__ == "__main__": cli(the, globals())
