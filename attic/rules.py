#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
rules : EXPERIMENT. one rule per class: the few x bins where that class
        is over-represented. A row goes to the rule that scores lowest.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B rules.py [OPTIONS] [COMMANDS]     (read left to right)

OPTIONS:
  -file    csv data             = ~/gits/moot/classify/diabetes.csv
  -repeats train:test splits    = 5
  -bins    bins per x column    = 5
  -top     bins in a rule       = 4
  -cap     train rows per class = 200
  -test    test rows per split  = 1000
  -dir     many csv files       = ~/gits/moot/classify
  -pick    how many files       = 10

COMMANDS:"""
import glob, os, random, sys, time
from data import mean, Tbl, within, xbins
from stats import auc
from lib import cli, csv, settings, xval
from classify import classify, perClass

the = settings(__doc__)

def bestBins(bins, rows, d, top=4):
  "The `top` of `bins` whose rows fall furthest below the mean d."
  bins = {k: 0 for k in bins}
  ds = [(d(r), r) for r in rows]
  mu = mean(x for x, _ in ds)
  for x, row in ds:
    for at, lo, hi in bins:
      if within(row[at], lo, hi): bins[(at, lo, hi)] += x - mu
  return sorted(bins.items(), key=lambda z: z[1])[:top]

def score(bins, row):
  "Sum of the scores of the bins that row is in; lower is better."
  return sum(w for (at, lo, hi), w in bins if within(row[at], lo, hi))

def ruler(bins, rows, y, top=4):
  "A function: row -> {class: score}; higher is more that class."
  n = {}
  for r in rows: n[y(r)] = n.get(y(r), 0) + 1
  rules = {k: [(b, w / n[k]) for b, w in                # per class size
               bestBins(bins, rows, lambda r: y(r) != k, top)] for k in n}
  prior = {k: 1e-6 * v / len(rows) for k, v in n.items()}   # the fallback
  return lambda row: {k: prior[k] - score(rules[k], row) for k in rules}

def compare(file):
  "(auc, acc) of rules at some tops, and of the forest, on one file."
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  y = lambda r: r[at]
  bins = list(xbins(tbl, the.bins))        # x values only: no labels used
  tops = (the.top, 2 * the.top, len(bins))
  out = {t: [] for t in (*tops, "forest")}
  for train, test in xval(tbl.rows, the.repeats):
    rows = perClass([r for r in train if y(r) != "?"], the.cap, y)
    test = [r for r in test[:the.test] if y(r) != "?"]
    fns = {t: ruler(bins, rows, y, t) for t in tops}
    fns["forest"] = classify(tbl, rows, None, the.cap)
    for t, fn in fns.items():
      got = [(fn(r), y(r)) for r in test]
      a = mean(auc([(v.get(c, 0), k == c) for v, k in got])
               for c in {k for _, k in got})
      acc = mean(max(v, key=v.get) == k for v, k in got)
      out[t] += [(a, acc)]
  return len(tbl.rows), len(bins), {
    t: [round(100 * mean(x[i] for x in v)) for i in (0, 1)]
    for t, v in out.items()}

def test_compare():
  "Rules (4 bins, 8 bins, all bins) vs the forest, on a few random files."
  random.seed(1)
  files = [f for f in glob.glob(os.path.expanduser(the.dir) + "/*.csv")
           if os.path.getsize(f) < 3e6]
  print(f"  {'rows':>6} {'bins':>5} | {'top':>7} {'2top':>7} {'all':>7}"
        f" {'forest':>7} | secs  (each cell: auc acc)")
  for f in random.sample(sorted(files), the.pick):
    t = time.time()
    rows, nbins, d = compare(f)
    print(f"  {rows:6} {nbins:5} |",
          *[f"{a:3} {b:3}" for a, b in d.values()],
          f"| {time.time() - t:4.0f}  {os.path.basename(f)}", flush=True)

if __name__ == "__main__": cli(the, globals())
