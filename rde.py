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

# -- Summaries: a number column is (n, mu, m2); a symbol column, a dict ---
def is_num(c): return type(c) is not dict

def add(c, v):
  if v == "?": return c
  if not is_num(c): c[v] = c.get(v, 0) + 1; return c
  n, mu, m2 = c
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
  return {at: (0, 0, 0) if is_num(c) else {} for at, c in cols.items()}

def gap(c, v):                  # how far is v from a summary's middle? 0..1
  if v == "?" or c in ({}, (0, 0, 0)): return 0
  return abs(v - mid(c)) / the.bins if is_num(c) else 1 - c.get(v, 0) / sum(c.values())

def spread(c):  # sum of squared distances from the middle (syms: as 0/1 cols)
  if is_num(c): return c[2]           # m2 = n * variance
  n = sum(c.values())                 # n * gini = n - sum(x*x) / n
  return n - sum(x*x for x in c.values()) / n if n else 0

# -- RDE ------------------------------------------------------------------
# A prototype is the average of its first few examples (`egs`: real rows;
# egs[0] made us add it). Then it never moves. Each row is binned (`u`).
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
    i.cols = {at: add(c, row[at]) for at, c in i.cols.items()}
    u = {at: i.bin(c, row[at]) for at, c in i.cols.items()}
    if not i.protos or i.odd(u): i.label(u, row)

  def bin(i, c, v):                 # numbers: 0..bins-1. Symbols: top few
    if v == "?": return v
    if is_num(c): return int(the.bins * norm(c, v))
    return v if v in sorted(c, key=c.get, reverse=True)[:the.bins-1] else "other"

  def odd(i, u):     # further than this prototype's usual row? (or new)
    p = i.near(u)
    d, old = i.dist(p, u), p.seen
    p.seen = add(old, d)
    return old[0] < 2 or d > mid(old)

  def label(i, u, row):                     # the only use of the klass
    k = row[i.at]; i.asked += 1
    one = i.klasses.setdefault(k, empty(i.cols))
    for cols in (i.all, one):
      for at in cols: cols[at] = add(cols[at], u[at])
    i.w = {at: i.weight(at) for at in i.cols}
    i.learn(u, k, row)
    add(i.ks, k); add(i.near(u).ks, k)

  def weight(i, at):  # does the klass shrink this column's spread? .01..1
    b4, now = spread(i.all[at]), sum(spread(k[at]) for k in i.klasses.values())
    return .01 + (max(0, 1 - now / b4) if b4 > 1e-9 else 0)

  def learn(i, u, k, row):
    p = i.protos and i.near(u)
    if p and p.klass == k:
      if len(p.egs) < the.keep:
        p.egs += [row]
        p.cols = {at: add(c, u[at]) for at, c in p.cols.items()}
    elif not p or i.dist(p, u) > 0:
      i.protos += [o(klass=k, egs=[row], ks={}, seen=(0, 0, 0),
                     cols={at: add(c, u[at]) for at, c in empty(i.cols).items()})]

  def near(i, u): return min(i.protos, key=lambda p: i.dist(p, u))

  def dist(i, p, u):
    return (sum(w * gap(p.cols[at], u[at]) for at, w in i.w.items())
            / sum(i.w.values()))

  def shares(i, p):                         # klass shares, smoothed
    a, b = sum(p.ks.values()), sum(i.ks.values())
    return {k: (p.ks.get(k, 0) + the.more * x / b) / (a + the.more)
            for k, x in i.ks.items()}

  def votes(i, row):                        # closer prototypes count more
    u = {at: i.bin(c, row[at]) for at, c in i.cols.items()}
    out = dict.fromkeys(i.ks, 0)
    for p in i.protos:
      near = 1 / (the.near + i.dist(p, u)) ** 2
      for k, x in i.shares(p).items(): out[k] += near * x
    z = sum(out.values()); return {k: x / z for k, x in out.items()}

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

def main(file):                             # 5 x 2 cross-validation
  names, *rows = csv(file); random.seed(the.seed); got = []
  for _ in range(5):
    rows = shuffle(rows)
    for train, test in ((rows[0::2], rows[1::2]), (rows[1::2], rows[0::2])):
      m = RDE(names)
      for r in train: m.add(r)
      got += [(auc(m, test), 100*mean(m.guess(r) == r[m.at] for r in test),
               100*m.asked/len(train), len(m.protos))]
  print("auc {:3.0f}  acc {:3.0f}  %asked {:3.0f}  prototypes {:3.0f}  "
        .format(*map(mean, zip(*got))) + file.split("/")[-1])

if __name__ == "__main__":
  for f in sys.argv[1:]: main(f)
