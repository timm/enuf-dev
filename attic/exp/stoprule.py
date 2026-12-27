#!/usr/bin/env -S python3 -B
"""stoprule.py: can one gain threshold replace pick()'s 70/30 holdout?

Grow groups while the best cut's gain is at least ALPHA of the node's
y-diversity (sum of squares for Num y, entropy for Sym y).  If some
alpha matches pick() on regression AND leaves classification alone
(depth 0 almost everywhere), then bins.py loses pick and both tasks
share one grow.  Usage: python3 -B etc/exp/stoprule.py reg|cls [N]
"""
import glob, json, math, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
import bins
from classify import perClass, rules as crules
from data import disty, mean, Tbl
from lib import csv, xval
from regress import rules as rrules
from stats import auc

ALPHAS = (1/64, 1/32, 1/16, 1/8)

def cutg(items, leaf, num):
  "Best (gain, bin, div0): drop in sum-of-squares or entropy."
  n = len(items); ys = [y for _, _, y in items]
  ent = lambda d, m: -sum(v/m * math.log(v/m + 1e-32) for v in d.values())
  if num:
    tot = sum(ys); div0 = sum(v*v for v in ys) - tot*tot/n
  else:
    kall = {}
    for y in ys: kall[y] = kall.get(y, 0) + 1
    div0 = n * ent(kall, n)
  cn = {}; cs = {}; ck = {}
  for _, bins_, y in items:
    for b in bins_:
      cn[b] = cn.get(b, 0) + 1
      if num: cs[b] = cs.get(b, 0) + y
      else: ck.setdefault(b, {})[y] = ck.get(b, {}).get(y, 0) + 1
  best, bb = 0, None
  for b, cnt in cn.items():
    if leaf <= cnt <= n - leaf:
      if num:
        g = cs[b]**2/cnt + (tot-cs[b])**2/(n-cnt) - tot*tot/n
      else:
        no = {k: v - ck[b].get(k, 0) for k, v in kall.items()
              if v - ck[b].get(k, 0) > 0}
        g = div0 - cnt*ent(ck[b], cnt) - (n-cnt)*ent(no, n-cnt)
      if g > best + 1e-12: best, bb = g, b
  return best, bb, div0

def grow(idx, rows, ys, alpha, mk, num, leaf=15, depth=6):
  def rec(items, d):
    gain, bb, div0 = (0, None, 1) if d == 0 or len(items) < 2*leaf \
                     else cutg(items, leaf, num)
    if bb is None or gain < alpha * (div0 + 1e-32):
      return ("leaf", mk([r for r,_,_ in items], [y for _,_,y in items]))
    return (bb, rec([it for it in items if bb in it[1]], d-1),
                rec([it for it in items if bb not in it[1]], d-1))
  t = rec([(r, set(idx[id(r)]), y) for r, y in zip(rows, ys)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def reg_go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    cuts = 10 if len(tbl.rows) >= 500 else 5
    bs, at_ = bins.index(tbl, cuts)
    idx = {id(r): at_(r) for r in tbl.rows}
    out = {}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train[:4000], 1000)
      test = test[:1000]
      ys = [y(r) for r in rows]
      o = bins.order(idx, rows, ys, bs)
      def mk(rs, yy):
        oo = bins.order(idx, rs, yy, bs) if len(rs) > 30 else o
        return bins.add(idx, rs, yy, bs, 8, oo)
      fns = {f"a={a:g}": grow(idx, rows, ys, a, mk, True) for a in ALPHAS}
      mu = mean(ys)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, f in fns.items():
        out.setdefault(n, []).append(
          100 * (1 - mean(abs(f(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

def cls_go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs, at_ = bins.index(tbl, 5)
    idx = {id(r): at_(r) for r in tbl.rows}
    y = lambda r: r[at]; out = {}
    for train, test in xval(tbl.rows, 5):
      rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      ks = [y(r) for r in rows]
      if len(set(ks)) < 2 or not test: continue
      def mk(rs, kk):
        return bins.pairs(idx, rs, kk, bs, 6) if len(set(kk)) > 1 else \
               (lambda r, k0=kk[0]: {k0: 1.0})
      for a in ALPHAS:
        f = grow(idx, rows, ks, a, mk, False, leaf=20)
        got = [(f(r), y(r)) for r in test]
        out.setdefault(f"a={a:g}", []).append(100 * mean(
          auc([(v.get(c, -1e9), k == c) for v, k in got])
          for c in {k for _, k in got}))
    if not out: return None
    return {"file": os.path.basename(file),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

if __name__ == "__main__":
  mode = sys.argv[1]
  dirs = ["classify"] if mode == "cls" else ["regression", "optimize/config"]
  files = sorted((f for d in dirs
                  for f in glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv"))),
                 key=os.path.getsize)
  if len(sys.argv) > 2: files = files[:int(sys.argv[2])]
  go = cls_go if mode == "cls" else reg_go
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
