#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
classify : what a discrete y asks of groups' five verbs.  Per class,
           the best bin of every attribute (a class peaks somewhere),
           plus the bin pairs of its strongest attributes, pruned;
           every bin a row matches votes for its class.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -B classify.py [OPTIONS] [COMMANDS]  (read left to right)

OPTIONS:
  -file    csv data             = ~/gits/moot/classify/diabetes.csv
  -repeats train:test splits    = 5
  -cap     train rows per class = 200
  -bins    bins per x column    = 5
  -test    test rows per split  = 1000
  -dir     many csv files       = ~/gits/moot/classify
  -jobs    processes, for -moot = 8

COMMANDS:"""
import groups
from data import add, adds, mean, Num, sd, Sym, Tbl, within, xbins
from stats import auc
from lib import cli, csv, many, settings, shuffle, xval

the = settings(__doc__)

# -- Bins -----------------------------------------------------------------

def perClass(rows, n, key=lambda r: 0):
  "Shuffled rows, keeping at most n per class (as named by key)."
  seen, out = {}, []
  for r in shuffle(rows):
    k = key(r); seen[k] = seen.get(k, 0) + 1
    if seen[k] <= n: out += [r]
  return out

def wscore(sym, k, nk, N):
  "How under-represented class k is in this container; lower is better."
  return (nk[k] / N * sum(sym.values()) - sym.get(k, 0)) / nk[k]

def bests(g, nb, bs, nk, N, k):
  "For class k, (w, bin) of its best bin per attribute, strongest first."
  best = {}
  for b in range(nb):
    w = wscore(g.get(b, {}), k, nk, N); a = bs[b][0]
    if a not in best or w < best[a][0]: best[a] = (w, b)
  return sorted(best.values())

def duos(idx, bs, attrs, memo):
  """id(row) -> its (bin, bin) cells over `attrs`, remembered.  Classes
  sharing an attribute set then share one walk, and scoring a row does
  not redo what learning already did.  Without this, a 26-class table
  of 618 columns (isolet) walked its rows 26 times, and again per
  prediction: 114 seconds for one fold."""
  key = tuple(sorted(attrs))
  if key not in memo:
    memo[key] = {i: groups.duos(mine, bs, attrs) for i, mine in idx.items()}
  return memo[key]

def cells(idx, rows, ks, bs, attrs, memo):
  "Per (bin, bin) cell of `attrs`, a Sym of the classes seen there."
  mine = duos(idx, bs, attrs, memo); g = {}
  for r, k in zip(rows, ks):
    for key in mine[id(r)]:
      g[key] = add(g.get(key, Sym()), k)
  return g

def weigh(idx, rows, ks, bs, n=8, k=4):
  """Per class: its best bin of every attribute (a class PEAKS, so one
  bin says `members live here`), plus the (bin, bin) cells of its `n`
  strongest attributes -- conjunctions no sum of single bins can say
  (+2.4 AUC, winning on 86 of 120 sets)."""
  N = len(rows); nk = adds(ks, Sym()); g = groups.label(idx, rows, ks, Sym)
  best = {c: bests(g, len(bs), bs, nk, N, c) for c in nk}
  strong = {c: set(bs[b][0] for _, b in best[c][:n]) for c in nk}
  w = {c: dict((x, v) for v, x in best[c]) for c in nk}
  memo = {}
  for c in nk:
    for key, sym in cells(idx, rows, ks, bs, strong[c], memo).items():
      m = sum(sym.values())
      if m >= k: w[c][key] = wscore(sym, c, nk, N) * groups.shrink(m, k)
  mine = {c: duos(idx, bs, strong[c], memo) for c in nk}
  return w, lambda r, c: idx[id(r)] + mine[c][id(r)]

def vote(rows, ks, w, matched):
  "Every matched container votes for its class; loudest class wins."
  nk = adds(ks, Sym()); N = len(ks)
  def tally(r):
    "Per class, the summed weight of the containers r matches."
    return {c: -sum(rule.get(x, 0) for x in matched(r, c))
            for c, rule in w.items()}
  # one walk, not one per class: `adds` per class would re-tally every
  # row for every class, which is rows x classes squared (48 classes
  # and 265 rows was 62M inner steps).
  st = {c: Num() for c in w}
  for r in rows:
    for c, v in tally(r).items(): st[c] = add(st[c], v)
  def score(r):
    "Each tally as a z-score, so classes compare; ties go to the big."
    return {c: (v - st[c][1]) / (sd(st[c]) + 1e-32)
               + 1e-6 * nk[c] / N
            for c, v in tally(r).items()}
  return score

def rules(tbl, rows=None, y=None):
  """A function: row -> {class: score}.  No grouping: the classes
  already partition y, and x-regions only fragment them -- measured
  three ways (-0.9, -6.1, -0.24).  See groups.py for the five verbs."""
  y = y or (lambda r: r[tbl.cols.klass])
  rows = rows or tbl.rows
  return groups.rules(tbl, rows, y, weigh, vote)

# -- Tests ----------------------------------------------------------------
def test_rules():
  "The rule for each class: its best bin per attribute, strongest first."
  tbl = Tbl(csv(the.file)); at = tbl.cols.klass
  y = lambda r: r[at]
  rows = perClass(tbl.rows, the.cap, y); ks = [y(r) for r in rows]
  bs, at_ = groups.index(tbl, the.bins)
  idx = {id(r): at_(r) for r in rows}
  N = len(rows); nk = adds(ks, Sym()); g = groups.label(idx, rows, ks, Sym)
  for c in nk:
    print(f"  {c}:")
    for w, b in bests(g, len(bs), bs, nk, N, c)[:4]:
      a, lo, hi = bs[b]
      print(f"   {w:7.3f}  {tbl.cols.names[a]:>12} = "
            f"{lo if lo == hi else f'{lo:g} .. {hi:g}'}")
  assert len(nk) > 1

def _classify(file):
  "Mean AUC, as a percent, on one file; None if it names no class."
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  if at is None: return None
  y = lambda r: r[at]; aucs = []
  for train, test in xval(tbl.rows, the.repeats):
    f = rules(tbl, perClass([r for r in train if y(r) != "?"], the.cap, y), y)
    got = [(f(r), y(r)) for r in test[:the.test] if y(r) != "?"]
    if len({k for _, k in got}) < 2: continue
    aucs += [mean(auc([(v.get(c, -1e9), k == c) for v, k in got])
                  for c in {k for _, k in got})]   # one class vs the rest
  return round(100 * mean(aucs)) if aucs else None

def test_classify():
  "AUC, as a percent, on the.file over the.repeats splits."
  print(" ", a := _classify(the.file), the.file)
  assert a > 50

def test_moot():
  "AUC of every csv under the.dir, the.jobs files at a time."
  aucs = many(_classify, the.dir, the.jobs)
  assert aucs[len(aucs) // 2] > 50

if __name__ == "__main__": cli(the, globals())
