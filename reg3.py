#!/usr/bin/env -S python3 -B
"""reg3 : EXPERIMENT. third round: additive model on bins, with medians,
interpolation between bins, clipped y; and the same inside a small tree."""
import glob, json, math, os, random, sys, multiprocessing
from data import adds, mean, sd, Tbl, within, xbins
from lib import csv, xval
from classify import perClass
from reg import med, TOPS, tname
from reg2 import order_of

def additive(idx, rows, ys, bs, top, order, rounds=3, k=2,
             stat="mean", interp=False, clip=False):
  "Points per bin, summed. Options: median, interpolate, clip y."
  if clip:
    s = sorted(ys); lo, hi = s[len(s) // 50], s[-1 - len(s) // 50]
    ys = [min(hi, max(lo, y)) for y in ys]
  mu = med(ys) if stat == "median" else mean(ys); N = len(rows)
  attrs = order[:top]; f = {}; pred = [mu] * N
  byattr = {a: [next((b for b in idx[id(r)] if bs[b][0] == a), None)
                for r in rows] for a in attrs}
  for _ in range(rounds):
    for a in attrs:
      col = byattr[a]; g = {}
      for i, b in enumerate(col):
        if b is not None:
          pred[i] -= f.get(b, 0); g.setdefault(b, []).append(ys[i] - pred[i])
      for b, v in g.items():
        f[b] = (med(v) if stat == "median" else sum(v) / len(v)) \
               * len(v) / (len(v) + k)
      for i, b in enumerate(col):
        if b is not None: pred[i] += f[b]
  if not interp:
    return lambda r: mu + sum(f.get(b, 0) for b in idx[id(r)])
  xs = {}
  for r in rows:
    for b in idx[id(r)]:
      if bs[b][1] != bs[b][2]: xs.setdefault(b, []).append(r[bs[b][0]])
  mid = {b: med(v) for b, v in xs.items()}
  def point(r, b):
    if b not in mid: return f.get(b, 0)
    a = bs[b][0]; v = r[a]; c = mid[b]
    o = b - 1 if v < c else b + 1
    if o not in mid or bs[o][0] != a or o not in f or mid[o] == c:
      return f.get(b, 0)
    t = min(1, max(0, (v - c) / (mid[o] - c)))
    return f.get(b, 0) + t * (f[o] - f.get(b, 0))
  keep = set(attrs)
  return lambda r: mu + sum(point(r, b) for b in idx[id(r)]
                            if bs[b][0] in keep)

def treed(idx, rows, ys, bs, depth, leafmaker, leaf=30):
  "A shallow tree on bins; `leafmaker(rows, ys)` models each leaf."
  def grow(items, d):
    n = len(items); tot = sum(y for _, _, y in items)
    end = lambda: ("leaf", leafmaker([r for r, _, _ in items],
                                     [y for _, _, y in items]))
    if d == 0 or n < 2 * leaf: return end()
    cn = {}; cs = {}
    for _, bins, y in items:
      for b in bins: cn[b] = cn.get(b, 0) + 1; cs[b] = cs.get(b, 0) + y
    best, bb = 0, None
    for b, c in cn.items():
      if leaf <= c <= n - leaf:
        gain = cs[b] ** 2 / c + (tot - cs[b]) ** 2 / (n - c) - tot ** 2 / n
        if gain > best + 1e-12: best, bb = gain, b
    if bb is None: return end()
    return (bb, grow([it for it in items if bb in it[1]], d - 1),
                grow([it for it in items if bb not in it[1]], d - 1))
  t = grow([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None or type(tbl.cols.all[at]) is dict: return None
    y = lambda r: r[at]; out = {}; IDX = {}
    BS = {xb: list(xbins(tbl, xb)) for xb in (5, 10)}
    def at_(bs):
      cols = {}
      for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
      return lambda r: [i for a, c in cols.items() for i in c
                        if within(r[a], bs[i][1], bs[i][2])]
    AT = {xb: at_(bs) for xb, bs in BS.items()}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train, 1000); test = test[:1000]
      ys = [y(r) for r in rows]; mu = mean(ys); fns = {}
      for xb, bs in BS.items():
        idx = IDX.setdefault(xb, {})
        for r in rows + test:
          if id(r) not in idx: idx[id(r)] = AT[xb](r)
        order = order_of(idx, rows, ys, bs)
        for stat in ("mean", "median"):
          for interp in (0, 1):
            for clip in (0, 1):
              tag = f"x{xb} add {stat}{' interp' if interp else ''}" \
                    f"{' clip' if clip else ''}"
              for top in TOPS:
                fns[f"{tag} top={tname(top)}"] = additive(
                  idx, rows, ys, bs, top, order, 3, 2, stat, interp, clip)
              if clip: continue
              for d in (1, 2, 3):
                mk = lambda rs, yy: additive(idx, rs, yy, bs, 10**9, order,
                                             3, 4, stat, interp, 0)
                fns[f"{tag} in tree depth={d}"] = treed(idx, rows, ys, bs,
                                                        d, mk)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, fn in fns.items():
        out.setdefault(n, []).append(
          1 - mean(abs(fn(r) - y(r)) for r in test) / base)
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(100 * mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    import traceback
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-300:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
