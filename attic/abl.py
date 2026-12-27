#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"abl : EXPERIMENT. ablation of cheap fixes to rules.py. Throwaway."
import glob, math, os, random, sys
from data import mean, sd, adds, Tbl, within, xbins
from stats import auc
from lib import csv, xval
from classify import perClass

def learn(idx, rows, ks, nb, top, how):
  "rules {k: {bin: w}}, plus a per-class score fixer; lower w = more k."
  N = len(rows); n = [0] * nb; m = {}; nk = {}
  for r, k in zip(rows, ks):
    nk[k] = nk.get(k, 0) + 1
    mk = m.setdefault(k, [0] * nb)
    for b in idx[id(r)]: n[b] += 1; mk[b] += 1
  rules = {}
  for k, mk in m.items():
    p = nk[k] / N
    if   how == "rate": w = [p - mk[b] / (n[b] + 1e-32) for b in range(nb)]
    elif how == "odds": w = [-math.log(((mk[b] + 1) / (nk[k] + 2)) /
                         ((n[b] - mk[b] + 1) / (N - nk[k] + 2)))
                         for b in range(nb)]
    else: w = [(p * n[b] - mk[b]) / nk[k] for b in range(nb)]
    best = sorted(range(nb), key=lambda b: w[b])
    best = [b for b in best if w[b] < 0] if top == "neg" else best[:top]
    rule = {b: w[b] for b in best}
    if how == "unit":
      z = sum(abs(v) for v in rule.values()) + 1e-32
      rule = {b: v / z for b, v in rule.items()}
    rules[k] = rule
  raw = lambda r: {k: -sum(rule.get(b, 0) for b in idx[id(r)])
                   for k, rule in rules.items()}
  prior = {k: 1e-6 * v / N for k, v in nk.items()}
  if how == "z":
    st = {k: adds(raw(r)[k] for r in rows) for k in rules}
    return lambda r: {k: (v - st[k][1]) / (sd(st[k]) + 1e-32) + prior[k]
                      for k, v in raw(r).items()}
  return lambda r: {k: v + prior[k] for k, v in raw(r).items()}

def one(file, bins, cap, top, how):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  bs = list(xbins(tbl, bins)); cols = {}
  for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
  idx = {id(r): [i for a, c in cols.items() for i in c
                 if within(r[a], bs[i][1], bs[i][2])] for r in tbl.rows}
  y = lambda r: r[at]; out = []
  for train, test in xval(tbl.rows, 5):
    rows = perClass([r for r in train if y(r) != "?"], cap, y)
    test = [r for r in test[:1000] if y(r) != "?"]
    fn = learn(idx, rows, [y(r) for r in rows], len(bs),
               len(bs) if top == "all" else top, how)
    got = [(fn(r), y(r)) for r in test]
    out += [(mean(auc([(v.get(c, -1e9), k == c) for v, k in got])
                  for c in {k for _, k in got}),
             mean(max(v, key=v.get) == k for v, k in got))]
  return [100 * mean(x[i] for x in out) for i in (0, 1)]

random.seed(1)
files = [f for f in glob.glob(os.path.expanduser(
          "~/gits/moot/classify/*.csv")) if os.path.getsize(f) < 3e6]
files = random.sample(sorted(files), 10)
med = lambda xs: sorted(xs)[len(xs) // 2 - 1: len(xs) // 2 + 1]
runs = [("baseline", 5, 200, None, "sum"),
        ("1 bins=3", 3, 200, None, "sum"), ("1 bins=7", 7, 200, None, "sum"),
        ("1 bins=10", 10, 200, None, "sum"),
        ("2 no cap", 5, 10**9, None, "sum"),
        ("3 rate", 5, 200, None, "rate"), ("4 unit", 5, 200, None, "unit"),
        ("6 odds", 5, 200, None, "odds"), ("7 z", 5, 200, None, "z")]
print(f"  {'fix':10} | {'top 4':>9} | {'top 8':>9} | {'all':>9} |"
      f" {'neg (5)':>9}    median auc acc")
for name, bins, cap, _, how in runs:
  cells = []
  for top in (4, 8, "all", "neg"):
    rs = [one(f, bins, cap, top, how) for f in files]
    cells += [f"{mean(med([r[0] for r in rs])):4.0f} "
              f"{mean(med([r[1] for r in rs])):4.0f}"]
  print(f"  {name:10} |", " | ".join(cells), flush=True)
