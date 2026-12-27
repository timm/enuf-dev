#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""reg : EXPERIMENT. regression by rules over x bins, single y.
score = 100 * (1 - MAE / MAE of always guessing the training mean)."""
import glob, json, math, os, random, sys, multiprocessing
from bisect import bisect_right
from bins import within, xbins
from data import disty, adds, mean, sd, Tbl
from lib import csv, xval
from classify import perClass
from regress import regress

TOPS = (10**9, 8, 4, 2, 1)
tname = lambda t: "all" if t > 8 else str(t)
med = lambda xs: sorted(xs)[len(xs) // 2]

# -- bands, then classify -------------------------------------------------
def profile(idx, rows, ks, bs, top):
  "Per class: best bin of each attribute, top attributes; z-scored sums."
  N = len(rows); nb = len(bs); n = [0] * nb; m = {}; nk = {}
  for r, k in zip(rows, ks):
    nk[k] = nk.get(k, 0) + 1; mk = m.setdefault(k, [0] * nb)
    for b in idx[id(r)]: n[b] += 1; mk[b] += 1
  rules = {}
  for k, mk in m.items():
    p = nk[k] / N; best = {}
    for b in range(nb):
      w = (p * n[b] - mk[b]) / nk[k]; a = bs[b][0]
      if a not in best or w < best[a][0]: best[a] = (w, b)
    rules[k] = {b: w for w, b in sorted(best.values())[:top]}
  raw = lambda r: {k: -sum(rule.get(b, 0) for b in idx[id(r)])
                   for k, rule in rules.items()}
  st = {k: adds(raw(r)[k] for r in rows) for k in rules}
  return lambda r: {k: (v - st[k][1]) / (sd(st[k]) + 1e-32) + 1e-6*nk[k]/N
                    for k, v in raw(r).items()}

def bander(ys, kind, B):
  "y -> band number. sd: width (4/B)*sd from mu-2sd; frq: equal counts."
  if kind == "sd":
    st = adds(ys); mu, s = st[1], sd(st) + 1e-32; w = 4 * s / B
    return lambda y: min(B - 1, max(0, int((y - (mu - 2 * s)) / w)))
  srt = sorted(ys)
  cuts = sorted(set(srt[len(srt) * i // B] for i in range(1, B)))
  return lambda y: bisect_right(cuts, y)

def banded(idx, rows, ys, bs, kind, B, top):
  "Two guessers: median y of the best band; score-weighted mix of those."
  band = bander(ys, kind, B); ks = [band(y) for y in ys]; g = {}
  for k, y in zip(ks, ys): g.setdefault(k, []).append(y)
  mid = {k: med(v) for k, v in g.items()}
  fn = profile(idx, rows, ks, bs, top)
  def one(r): v = fn(r); return mid[max(v, key=v.get)]
  def mix(r):
    v = fn(r); hi = max(v.values())
    w = {k: math.exp(2 * (x - hi)) for k, x in v.items()}
    return sum(w[k] * mid[k] for k in w) / sum(w.values())
  return one, mix

# -- direct: no bands -----------------------------------------------------
def direct(idx, rows, ys, bs, k=2):
  "Per bin: shrunk mean y. Per attribute: share of y variance explained."
  nb = len(bs); n = [0] * nb; s = [0] * nb; q = [0] * nb
  st = adds(ys); mu = st[1]; tot = st[2] + 1e-32
  for r, y in zip(rows, ys):
    for b in idx[id(r)]: n[b] += 1; s[b] += y; q[b] += y * y
  m = [(s[b] + k * mu) / (n[b] + k) for b in range(nb)]
  w = {}
  for b in range(nb):
    if n[b]:
      w[bs[b][0]] = w.get(bs[b][0], 0) + q[b] - s[b] * s[b] / n[b]
  w = {a: max(1e-3, 1 - v / tot) for a, v in w.items()}
  order = sorted(w, key=lambda a: -w[a])
  def maker(top, weighted, calib):
    keep = set(order[:top])
    def raw(r):
      num = den = 0
      for b in idx[id(r)]:
        a = bs[b][0]
        if a in keep:
          x = w[a] if weighted else 1; num += x * m[b]; den += x
      return num / den if den else mu
    if not calib: return raw
    ps = [raw(r) for r in rows]; pm = mean(ps)
    sxx = sum((p - pm) ** 2 for p in ps) + 1e-32
    beta = sum((p - pm) * (y - mu) for p, y in zip(ps, ys)) / sxx
    return lambda r: mu + beta * (raw(r) - pm)
  return maker

# -- tree over bins: real conjunctions ------------------------------------
def bintree(idx, rows, ys, nb, depth, leaf=4):
  "Split on the bin (in it / not in it) that most cuts y's variance."
  def grow(items, d):
    n = len(items); tot = sum(y for _, y in items)
    if d == 0 or n < 2 * leaf: return med([y for _, y in items])
    cn = {}; cs = {}
    for bins, y in items:
      for b in bins: cn[b] = cn.get(b, 0) + 1; cs[b] = cs.get(b, 0) + y
    best, bb = 0, None
    for b, c in cn.items():
      if leaf <= c <= n - leaf:
        gain = cs[b] ** 2 / c + (tot - cs[b]) ** 2 / (n - c) - tot ** 2 / n
        if gain > best + 1e-12: best, bb = gain, b
    if bb is None: return med([y for _, y in items])
    yes = [it for it in items if bb in it[0]]
    no = [it for it in items if bb not in it[0]]
    return (bb, grow(yes, d - 1), grow(no, d - 1))
  t = grow([(set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while type(node) is tuple: node = node[1] if node[0] in mine else node[2]
    return node
  return guess

# -- run ------------------------------------------------------------------
def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1:   # config: one goal
      at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1   # many goals: use d2h
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    bs = list(xbins(tbl, 5)); cols = {}; nb = len(bs)
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    idx = {}; out = {}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      train = train[:4000]                     # harness hands N
      rows = perClass(train, 1000)             # learner keeps <=1000
      test = test[:1000]        # xval shuffled: same rows for all
      ys = [y(r) for r in rows]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      mu = mean(ys); fns = {"guess median": lambda r, v=med(ys): v}
      fns["enuf forest"] = regress(tbl, y, rows, 1000)
      for kind in ("sd", "frq"):
        for B in (2, 3, 5, 10, 20):
          for top in TOPS:
            one, mix = banded(idx, rows, ys, bs, kind, B, top)
            fns[f"bands {kind} B={B} top={tname(top)} best"] = one
            fns[f"bands {kind} B={B} top={tname(top)} mix"] = mix
      mk = direct(idx, rows, ys, bs)
      for top in TOPS:
        for wt in (0, 1):
          for cal in (0, 1):
            fns[f"direct {'wavg' if wt else 'avg'}{'+fit' if cal else ''}"
                f" top={tname(top)}"] = mk(top, wt, cal)
      for d in (1, 2, 3, 4, 5, 6, 8):
        fns[f"bintree depth={d}"] = bintree(idx, rows, ys, nb, d)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, fn in fns.items():
        out.setdefault(n, []).append(
          1 - mean(abs(fn(r) - y(r)) for r in test) / base)
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(100 * mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:200]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
