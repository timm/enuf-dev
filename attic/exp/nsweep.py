#!/usr/bin/env -S python3 -B
"""nsweep.py: with eps=0.1 pruning, does n still matter?
reg: backfit over top n in {8, 12, all}.  cls: pairs over top n in {6, 8}.
Usage: python3 -B etc/exp/nsweep.py reg|cls [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
import bins
from classify import perClass
from data import adds, disty, mean, Sym, Tbl
from lib import csv, xval
from stats import auc
EPS = .1

def pruned(f):
  if not f: return f
  big = max(abs(w) for w in f.values()) or 1
  return {b: w for b, w in f.items() if abs(w) >= EPS * big}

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
      for n in (8, 12, 10**9):
        def mk(rs, yy, n=n):
          oo = bins.order(idx, rs, yy, bs) if len(rs) > 30 else o
          attrs = oo[:n]; keep = set(attrs)
          mu, f = bins.backfit(idx, rs, yy, bs, attrs, 3, 2)
          f = pruned(f)
          mid = bins.mids(idx, rs, bs)
          return lambda r: mu + sum(bins.interp(f, mid, bs, r, b)
                                    for b in idx[id(r)] if bs[b][0] in keep)
        fn = bins.gate(idx, rows, ys, bs, mk)
        mu0 = mean(ys)
        base = mean(abs(mu0 - y(r)) for r in test) + 1e-32
        out.setdefault(f"n={'all' if n>99 else n}", []).append(
          100 * (1 - mean(abs(fn(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file),
            **{k: round(mean(v), 1) for k, v in out.items()}}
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
      N = len(rows); nk = adds(ks, Sym()); g = bins.label(idx, rows, ks, Sym)
      best = {c: bins.bests(g, len(bs), bs, nk, N, c) for c in nk}
      for n in (6, 8):
        strong = {c: set(bs[b][0] for _, b in best[c][:n]) for c in nk}
        rules = {c: dict((b, w) for w, b in best[c]) for c in nk}
        for c in nk:
          gc = {}
          for r, kk in zip(rows, ks):
            for key in bins.duos(idx[id(r)], bs, strong[c]):
              gc[key] = bins.inc(gc.get(key, Sym()), kk)
          for key, sym in gc.items():
            m = sum(sym.values())
            if m >= 4:
              rules[c][key] = bins.wscore(sym, c, nk, N) * bins.shrink(m, 4)
        rules = {c: pruned(rule) for c, rule in rules.items()}
        members = lambda r, c, strong=strong: \
          idx[id(r)] + bins.duos(idx[id(r)], bs, strong[c])
        f = bins.summed(rules, members, rows, nk, N)
        got = [(f(r), y(r)) for r in test]
        out.setdefault(f"n={n}", []).append(100 * mean(
          auc([(v.get(c2, -1e9), k == c2) for v, k in got])
          for c2 in {k for _, k in got}))
    if not out: return None
    return {"file": os.path.basename(file),
            **{k: round(mean(v), 1) for k, v in out.items()}}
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
