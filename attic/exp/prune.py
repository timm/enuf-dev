#!/usr/bin/env -S python3 -B
"""prune.py: drop rule entries weaker than EPS of the rule's strongest.
Measures the explanation-size vs accuracy trade.
Usage: python3 -B etc/exp/prune.py reg|cls [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
import bins
from classify import perClass
from data import adds, disty, mean, Sym, Tbl
from lib import csv, xval
from stats import auc

EPS = (0, .025, .05, .075, .1, .15, .2, .3)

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
      for e in EPS:
        def mk(rs, yy, e=e):
          oo = bins.order(idx, rs, yy, bs) if len(rs) > 30 else o
          attrs = oo[:8]; keep = set(attrs)
          mu, f = bins.backfit(idx, rs, yy, bs, attrs, 3, 2)
          if e and f:
            big = max(abs(w) for w in f.values()) or 1
            f = {b: w for b, w in f.items() if abs(w) >= e * big}
          mid = bins.mids(idx, rs, bs)
          out.setdefault(f"_len e={e:g}", []).append(len(f))
          return lambda r: mu + sum(bins.interp(f, mid, bs, r, b)
                                    for b in idx[id(r)] if bs[b][0] in keep)
        fn = bins.gate(idx, rows, ys, bs, mk)
        mu0 = mean(ys)
        base = mean(abs(mu0 - y(r)) for r in test) + 1e-32
        out.setdefault(f"e={e:g}", []).append(
          100 * (1 - mean(abs(fn(r) - y(r)) for r in test) / base))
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
      N = len(rows); nk = adds(ks, Sym()); g = bins.label(idx, rows, ks, Sym)
      best = {c: bins.bests(g, len(bs), bs, nk, N, c) for c in nk}
      strong = {c: set(bs[b][0] for _, b in best[c][:6]) for c in nk}
      rules0 = {c: dict((b, w) for w, b in best[c]) for c in nk}
      for c in nk:
        gc = {}
        for r, kk in zip(rows, ks):
          for key in bins.duos(idx[id(r)], bs, strong[c]):
            gc[key] = bins.inc(gc.get(key, Sym()), kk)
        for key, sym in gc.items():
          n = sum(sym.values())
          if n >= 4:
            rules0[c][key] = bins.wscore(sym, c, nk, N) * bins.shrink(n, 4)
      members = lambda r, c: idx[id(r)] + bins.duos(idx[id(r)], bs, strong[c])
      for e in EPS:
        if e:
          rules = {}
          for c, rule in rules0.items():
            big = max(abs(w) for w in rule.values()) or 1
            rules[c] = {b: w for b, w in rule.items() if abs(w) >= e * big}
        else: rules = rules0
        out.setdefault(f"_len e={e:g}", []).append(
          mean(len(r2) for r2 in rules.values()))
        f = bins.summed(rules, members, rows, nk, N)
        got = [(f(r), y(r)) for r in test]
        out.setdefault(f"e={e:g}", []).append(100 * mean(
          auc([(v.get(c2, -1e9), k == c2) for v, k in got])
          for c2 in {k for _, k in got}))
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
