#!/usr/bin/env -S python3 -B
"""cap.py: does the optimizer's `at most 12 bins` cap help the other
two tasks, or is it a bust outside optimize?
Usage: python3 -B etc/exp/cap.py cls|reg [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
import groups
from classify import perClass, weigh as cweigh, vote as cvote
from data import adds, disty, mean, Sym, Tbl
from lib import csv, xval
from regress import weigh as rweigh, vote as rvote
from stats import auc

CAPS = (0, 6, 12, 24)

def capped(w, n):
  "Keep only the n strongest entries of each rule."
  if not n: return w
  cut = lambda f: dict(sorted(f.items(), key=lambda z: z[1])[:n])
  v = list(w.values())
  return ({c: cut(r) for c, r in w.items()}
          if v and isinstance(v[0], dict) else cut(w))

def rules(tbl, rows, y, weigh, vote, cuts, n, grouped):
  bs, at_ = groups.index(tbl, cuts)
  idx = {id(r): at_(r) for r in tbl.rows}
  ys = [y(r) for r in rows]
  def mk(rs, yy):
    w, matched = weigh(idx, rs, yy, bs)
    return vote(rs, yy, capped(groups.prune(w, .1), n), matched)
  return groups.group(idx, rows, ys, bs, mk) if grouped else mk(rows, ys)

def cls_go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    y = lambda r: r[at]; out = {}
    for train, test in xval(tbl.rows, 5):
      rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      if len(set(y(r) for r in rows)) < 2 or not test: continue
      for n in CAPS:
        f = rules(tbl, rows, y, cweigh, cvote, 5, n, False)
        got = [(f(r), y(r)) for r in test]
        out.setdefault(f"cap={n or 'none'}", []).append(100 * mean(
          auc([(v.get(c, -1e9), k == c) for v, k in got])
          for c in {k for _, k in got}))
    if not out: return None
    return {"file": os.path.basename(file),
            **{k: round(mean(v), 1) for k, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:100]}

def reg_go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict): return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    cuts = 10 if len(tbl.rows) >= 500 else 5
    out = {}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train[:4000], 1000); test = test[:1000]
      mu = mean(y(r) for r in rows)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n in CAPS:
        f = rules(tbl, rows, y, rweigh, rvote, cuts, n, True)
        out.setdefault(f"cap={n or 'none'}", []).append(
          100 * (1 - mean(abs(f(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file),
            **{k: round(mean(v), 1) for k, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:100]}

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
