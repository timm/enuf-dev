#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rde : ripple-down examples. Keep a few good examples, and add one
#       when you're wrong. (rdr3.py shows how we got here.)
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rde.py file.csv ...
# Row 1 names the columns. Upper case = number; "!" = klass; "X" = skip.
import sys, random, math
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o

the = o(bins=8,         # bins per number; symbols keep the top bins-1
        keep=3,         # examples per prototype
        more=2,         # smoothing: votes start with this many priors
        near=.05,       # so a distance of 0 cannot divide by 0
        seed=1234567891)

# Names: col = a column summary: num (n, mu, m2) or sym {value: count}.
# v = one value. row = a raw row (list). brow = a binned row {at: bin}.
# at = a column index. klass = a class label. proto = a prototype.

# -- Summaries ------------------------------------------------------------
def is_num(col): return type(col) is not dict

def add(col, v):
  if v == "?": return col
  if not is_num(col): col[v] = col.get(v, 0) + 1; return col
  n, mu, m2 = col
  n += 1; d = v - mu; mu += d / n
  return n, mu, m2 + d * (v - mu)

def mid(num): return num[1]
def sd(num):
  n, mu, m2 = num
  return 0 if n < 2 else (m2 / (n - 1)) ** .5

def norm(num, v):
  z = max(-3, min(3, (v - mid(num)) / (sd(num) + 1e-32)))
  return 1 / (1 + math.exp(-1.7 * z))

def empty(cols):
  return {at: (0, 0, 0) if is_num(col) else {} for at, col in cols.items()}

def gap(col, v):              # how far is v from a summary's middle? 0..1
  if v == "?" or col in ({}, (0, 0, 0)): return 0
  return (abs(v - mid(col)) / the.bins if is_num(col) else
          1 - col.get(v, 0) / sum(col.values()))

def spread(col):          # sum of squared distances from the middle
                          # (symbols: as if each were a 0/1 column)
  if is_num(col): return col[2]           # m2 = n * variance
  n = sum(col.values())                   # n * gini = n - sum(x*x) / n
  return n - sum(x*x for x in col.values()) / n if n else 0

# -- RDE ------------------------------------------------------------------
# A prototype is the average of its first few examples (`egs`: real rows;
# egs[0] made us add it). Then it never moves.
# Learn: ask the nearest prototype. Right? It may keep the row. Wrong? Add
# a prototype. Only ask for labels on odd rows. Guess: all prototypes vote.
class RDE:
  def __init__(i, names):
    i.cols = {}                           # x columns: at -> raw summary
    for at, s in enumerate(names):
      if s[-1] == "!": i.at = at          # the klass column
      elif s[-1] not in "+-X":            # skip goals, and X = ignore
        i.cols[at] = (0, 0, 0) if s[0].isupper() else {}   # Upper = number
    i.all     = empty(i.cols)   # bin counts over all labelled rows
    i.klasses = {}              # bin counts per klass
    i.w       = {}              # column weights: how well each splits klasses
    i.ks      = {}              # klass counts over labelled rows
    i.protos  = []              # the prototypes
    i.asked   = 0               # how many labels we asked for

  def add(i, row):
    i.cols = {at: add(col, row[at]) for at, col in i.cols.items()}
    brow = i.binned(row)
    if not i.protos or i.odd(brow): i.label(brow, row)

  def binned(i, row):
    return {at: i.bin(col, row[at]) for at, col in i.cols.items()}

  def bin(i, col, v):             # numbers: 0..bins-1. Symbols: top few
    if v == "?": return v
    if is_num(col): return int(the.bins * norm(col, v))
    top = sorted(col, key=col.get, reverse=True)[:the.bins-1]
    return v if v in top else "other"

  def odd(i, brow):  # further than this prototype's usual row? (or new)
    proto = i.near(brow)
    d, old = i.dist(proto, brow), proto.seen
    proto.seen = add(old, d)
    return old[0] < 2 or d > mid(old)

  def label(i, brow, row):                  # the only use of the klass
    klass = row[i.at]; i.asked += 1
    if klass not in i.klasses: i.klasses[klass] = empty(i.cols)
    one = i.klasses[klass]
    for cols in (i.all, one):
      for at in cols: cols[at] = add(cols[at], brow[at])
    i.w = {at: i.weight(at) for at in i.cols}
    i.learn(brow, klass, row)
    add(i.ks, klass); add(i.near(brow).ks, klass)

  def weight(i, at):  # does the klass shrink this column's spread? .01..1
    b4  = spread(i.all[at])
    now = sum(spread(cols[at]) for cols in i.klasses.values())
    return .01 + (max(0, 1 - now / b4) if b4 > 1e-9 else 0)

  def learn(i, brow, klass, row):
    proto = i.protos and i.near(brow)
    if proto and proto.klass == klass:
      if len(proto.egs) < the.keep:
        proto.egs += [row]
        proto.cols = {at: add(col, brow[at]) for at, col in proto.cols.items()}
    elif not proto or i.dist(proto, brow) > 0:
      i.protos += [o(klass=klass, egs=[row], ks={}, seen=(0, 0, 0),
                     cols={at: add(col, brow[at])
                           for at, col in empty(i.cols).items()})]

  def near(i, brow):
    return min(i.protos, key=lambda proto: i.dist(proto, brow))

  def dist(i, proto, brow):
    return (sum(w * gap(proto.cols[at], brow[at]) for at, w in i.w.items())
            / sum(i.w.values()))

  def shares(i, proto):                     # klass shares, smoothed
    a, b = sum(proto.ks.values()), sum(i.ks.values())
    return {klass: (proto.ks.get(klass, 0) + the.more * n / b) / (a + the.more)
            for klass, n in i.ks.items()}

  def votes(i, row):                        # closer prototypes count more
    brow, out = i.binned(row), dict.fromkeys(i.ks, 0)
    for proto in i.protos:
      near = 1 / (the.near + i.dist(proto, brow)) ** 2
      for klass, x in i.shares(proto).items(): out[klass] += near * x
    z = sum(out.values()); return {klass: x / z for klass, x in out.items()}

  def guess(i, row): v = i.votes(row); return max(v, key=v.get)
  def leaves(i): return i.protos

# -- Try it ---------------------------------------------------------------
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

# Chance a row of some klass gets more votes for it than other rows do.
# Averaged over klasses, weighted by their size. Blind guessing = 50.
def auc(model, rows):
  V, n, tot = [(r[model.at], model.votes(r)) for r in rows], 0, 0
  for klass in {y for y, _ in V}:
    pos = [v.get(klass, 0) for y, v in V if y == klass]
    neg = sorted(v.get(klass, 0) for y, v in V if y != klass)
    if neg:
      n += len(pos)
      tot += sum(bisect_left(neg, x) + bisect_right(neg, x)
                 for x in pos) / 2 / len(neg)
  return 100 * tot / n if n else 50

def main(file):                             # 5 x 2 cross-validation
  names, *rows = csv(file); random.seed(the.seed); got = []
  for _ in range(5):
    rows = shuffle(rows)
    for train, test in ((rows[0::2], rows[1::2]), (rows[1::2], rows[0::2])):
      model = RDE(names)
      for r in train: model.add(r)
      got += [(auc(model, test),
               100*mean(model.guess(r) == r[model.at] for r in test),
               100*model.asked/len(train), len(model.protos))]
  print("auc {:3.0f}  acc {:3.0f}  %asked {:3.0f}  prototypes {:3.0f}  "
        .format(*map(mean, zip(*got))) + file.split("/")[-1])

if __name__ == "__main__":
  for f in sys.argv[1:]: main(f)
