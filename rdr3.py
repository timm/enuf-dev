#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rdr3 : ripple-down rules, in five rungs. Each adds one idea.
#   RDR0 : what is the simplest thing that works?
#   RDR1 : which column should we split on?
#   RDR2 : which rows are worth a label?
#   RDR3 : who decides the answer?
#   RDR4 : how do we make it fast?
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rdr3.py file.csv ...
# Row 1 names the columns. Upper case = number; "!" = klass; "X" = skip.
import sys, random, math
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o

BINS, MORE, NEAR, SEED = 8, 2, .05, 1234567891

# -- Summaries: a number column is (n, mu, m2); a symbol column, a dict ---
def add(c, v):
  if v == "?": return c
  if type(c) is dict: c[v] = c.get(v, 0) + 1; return c
  n, mu, m2 = c; n += 1; d = v - mu; mu += d / n
  return n, mu, m2 + d * (v - mu)

def mid(num): return num[1]
def sd(num): return 0 if num[0] < 2 else (num[2] / (num[0] - 1)) ** .5

def norm(num, v):                                  # squash v to 0..1
  z = max(-3, min(3, (v - mid(num)) / (sd(num) + 1e-32)))
  return 1 / (1 + math.exp(-1.7 * z))

def empty(cols):
  return {at: {} if type(c) is dict else (0, 0, 0) for at, c in cols.items()}

def gap(c, v):                  # how far is v from a summary's middle? 0..1
  if v == "?" or c in ({}, (0, 0, 0)): return 0
  if type(c) is dict: return 1 - c.get(v, 0) / sum(c.values())
  return abs(v - mid(c)) / BINS

# -- RDR0: the simplest thing that works ----------------------------------
# Walk to a leaf. Right? Update its summary. Wrong? Split it, on the
# column where the new case is furthest from the leaf's usual case.
# No rows are stored. `u` is a row, after binning.
class RDR0:
  def __init__(i, names):
    i.at = next(at for at, s in enumerate(names) if s[-1] == "!")
    i.cols = {at: (0, 0, 0) if s[0].isupper() else {}
              for at, s in enumerate(names) if s[-1] not in "+-!X"}
    i.root, i.ks, i.asked = None, {}, 0

  def add(i, row): i.label(i.see(row), row)

  def see(i, row):                          # needs no label
    i.cols = {at: add(c, row[at]) for at, c in i.cols.items()}
    return i.bins(row)

  def label(i, u, row):                     # the only use of the klass
    k = row[i.at]; i.asked += 1
    i.learn(u, k, row)
    add(i.ks, k); add(i.leaf(u).ks, k)

  def learn(i, u, k, row):
    if not i.root: i.root = i.Leaf(u, k); return
    n = i.leaf(u)
    if n.klass == k: n.cols = {at: add(c, u[at]) for at, c in n.cols.items()}
    else:
      at = max(u, key=lambda at: i.score(n, u, at))
      if gap(n.cols[at], u[at]) > 0:
        old = None if type(n.cols[at]) is dict else mid(n.cols[at])
        n.no, n.yes, n.test = o(**vars(n)), i.Leaf(u, k), (at, u[at], old)

  def Leaf(i, u, k):
    return o(test=None, klass=k, ks={}, seen=(0, 0, 0),
             cols={at: add(c, u[at]) for at, c in empty(i.cols).items()})

  def leaf(i, u):
    n = i.root
    while n.test: n = n.yes if i.passes(n.test, u) else n.no
    return n

  def passes(i, test, u):                   # nearer the new case, or old?
    at, new, old = test
    if u[at] == "?": return False
    return (u[at] == new if old is None else
            abs(u[at] - new) < abs(u[at] - old))

  def leaves(i, n=None):
    n = n or i.root
    return i.leaves(n.yes) + i.leaves(n.no) if n.test else [n]

  def shares(i, n):                         # klass shares, smoothed
    a, b = sum(n.ks.values()), sum(i.ks.values())
    return {k: (n.ks.get(k, 0) + MORE * x / b) / (a + MORE)
            for k, x in i.ks.items()}

  # The rest is what the later rungs change.
  def bins(i, row): return {at: i.bin(c, row[at]) for at, c in i.cols.items()}
  def bin(i, c, v):
    return v if v == "?" or type(c) is dict else int(BINS * norm(c, v))
  def score(i, n, u, at): return gap(n.cols[at], u[at])
  def votes(i, row): return i.shares(i.leaf(i.bins(row)))
  def guess(i, row): return i.leaf(i.bins(row)).klass

# -- RDR1: which column should we split on? -------------------------------
# Rare symbols (e.g. ids) look far from everything, so RDR0 loves them.
# Fixes: keep the top few symbols; prefer the commoner symbol; and trust
# columns whose spread shrinks once we know the klass.
def spread(c):                              # nums: m2. syms: n * gini
  if type(c) is not dict: return c[2]
  n = sum(c.values()); return n - sum(x*x for x in c.values()) / n if n else 0

class RDR1(RDR0):
  def __init__(i, names):
    super().__init__(names); i.all, i.klasses, i.w = empty(i.cols), {}, {}

  def bin(i, c, v):
    if v == "?" or type(c) is not dict: return super().bin(c, v)
    return v if v in sorted(c, key=c.get, reverse=True)[:BINS-1] else "other"

  def label(i, u, row):
    one = i.klasses.setdefault(row[i.at], empty(i.cols))
    for cols in (i.all, one):
      for at in cols: cols[at] = add(cols[at], u[at])
    i.w = {at: i.weight(at) for at in i.cols}
    super().label(u, row)

  def weight(i, at):                        # .01 so it is never 0
    b4, now = spread(i.all[at]), sum(spread(k[at]) for k in i.klasses.values())
    return .01 + (max(0, 1 - now / b4) if b4 > 1e-9 else 0)

  def score(i, n, u, at):
    c = i.cols[at]
    return (i.w[at] * gap(n.cols[at], u[at]),
            c.get(u[at], 0) if type(c) is dict else 0)

# -- RDR2: which rows are worth a label? ----------------------------------
# Only the odd ones: further from their leaf than that leaf's usual row.
class RDR2(RDR1):
  def add(i, row):
    u = i.see(row)
    if not i.root or i.odd(u): i.label(u, row)

  def odd(i, u):                            # always ask about new leaves
    n = i.leaf(u); d, old = i.dist(n, u), n.seen
    n.seen = add(old, d)
    return old[0] < 2 or d > mid(old)

  def dist(i, n, u):
    return (sum(w * gap(n.cols[at], u[at]) for at, w in i.w.items())
            / sum(i.w.values()))

# -- RDR3: who decides the answer? ----------------------------------------
# Every leaf votes, and closer leaves count more.
class RDR3(RDR2):
  def votes(i, row):
    u, out = i.bins(row), dict.fromkeys(i.ks, 0)
    for n in i.leaves():
      near = 1 / (NEAR + i.dist(n, u)) ** 2
      for k, x in i.shares(n).items(): out[k] += near * x
    z = sum(out.values()); return {k: x / z for k, x in out.items()}

  def guess(i, row): v = i.votes(row); return max(v, key=v.get)

# -- RDR4: how do we make it fast? ----------------------------------------
# Same answers. Each leaf caches its columns' middles, rebuilt only when
# the leaf learns (`learn` gives it a new `cols`), so `dist` stops calling
# `gap` and `mid` for every column of every leaf.
def middle(c):                  # what `gap` needs from c, worked out once
  if c in ({}, (0, 0, 0)): return None
  if type(c) is not dict: return mid(c)
  n = sum(c.values()); return {v: 1 - x / n for v, x in c.items()}

def gapm(m, v):                 # `gap`, from a cached middle
  if v == "?" or m is None: return 0
  return m.get(v, 1) if type(m) is dict else abs(v - m) / BINS

class RDR4(RDR3):
  def dist(i, n, u):
    if getattr(n, "of", None) is not n.cols:     # leaf learnt? rebuild
      n.of, n.mid = n.cols, {at: middle(c) for at, c in n.cols.items()}
    return (sum(w * gapm(n.mid[at], u[at]) for at, w in i.w.items())
            / sum(i.w.values()))

# -- Try them all ---------------------------------------------------------
def coerce(s):
  for f in (int, float):
    try: return f(s)
    except ValueError: pass
  return s.strip()

def csv(file):
  with open(file, encoding="utf-8") as f:
    return [[coerce(x) for x in s.split(",")] for s in f if s.strip()]

def mean(xs): xs = list(xs); return sum(xs) / len(xs)
def shuffle(xs): xs = xs[:]; random.shuffle(xs); return xs

# Chance that a row of klass k gets more votes for k than other rows do.
# Averaged over klasses, weighted by their size. Blind guessing = 50.
def auc(m, rows):
  V, n, tot = [(r[m.at], m.votes(r)) for r in rows], 0, 0
  for k in {y for y, _ in V}:
    pos = [v.get(k, 0) for y, v in V if y == k]
    neg = sorted(v.get(k, 0) for y, v in V if y != k)
    if neg:
      n += len(pos)
      tot += sum(bisect_left(neg, p) + bisect_right(neg, p)
                 for p in pos) / 2 / len(neg)
  return 100 * tot / n if n else 50

def folds(rows):                            # 5 x 2 cross-validation
  for _ in range(5):
    rows = shuffle(rows)
    for k in (0, 1): yield rows[k::2], rows[1-k::2]

def compare(file, rungs):
  names, *rows = csv(file)
  print(f"\n{file.split('/')[-1]}\n      auc  acc  %asked  leaves")
  for rung in rungs:
    random.seed(SEED); got = []
    for train, test in folds(rows):
      m = rung(names)
      for r in train: m.add(r)
      got += [(auc(m, test), 100*mean(m.guess(r) == r[m.at] for r in test),
               100*m.asked/len(train), len(m.leaves()))]
    print(f"{rung.__name__}  {{:3.0f}}  {{:3.0f}}  {{:6.0f}}  {{:6.0f}}"
          .format(*map(mean, zip(*got))))

if __name__ == "__main__":
  for f in sys.argv[1:]: compare(f, (RDR0, RDR1, RDR2, RDR3, RDR4))
