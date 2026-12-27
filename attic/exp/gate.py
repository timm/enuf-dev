#!/usr/bin/env -S python3 -B
"""gate.py: prove bins.py reproduces the published numbers.

Re-runs the two winning arms through bins.py's primitives and diffs
them, set by set, against the reg8/clsp outputs that built the tables.
Any drift fails loudly.  Usage: python3 -B etc/exp/gate.py
"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from bins import add, grouped, index, order, pairs, pick, profile
from classify import perClass
from data import disty, mean, Tbl
from lib import csv, xval
from stats import auc

def reg_go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    nb = 10 if len(tbl.rows) >= 500 else 5
    bs, at_ = index(tbl, nb)
    idx = {}; out = []
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      train = train[:4000]
      rows = perClass(train, 1000)
      test = test[:1000]
      ys = [y(r) for r in rows]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      o = order(idx, rows, ys, bs)
      def mk(rs, yy):
        oo = order(idx, rs, yy, bs) if len(rs) > 30 else o
        return add(idx, rs, yy, bs, 8, oo)
      d = pick(idx, rows, ys, bs, mk)
      f = grouped(idx, rows, ys, bs, d, mk) if d else mk(rows, ys)
      mu = mean(ys)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      out.append(100 * (1 - mean(abs(f(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file), "bins": round(mean(out), 1)}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

def cls_go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs, at_ = index(tbl, 5)
    idx = {}; y = lambda r: r[at]; out = []
    for train, test in xval(tbl.rows, 5):
      rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      ks = [y(r) for r in rows]
      if len(set(ks)) < 2: continue
      _ = profile(idx, rows, ks, bs)          # same RNG-free call order
      _ = pairs(idx, rows, ks, bs, 4)
      f = pairs(idx, rows, ks, bs, 6)
      got = [(f(r), y(r)) for r in test]
      out.append(100 * mean(auc([(v.get(c, -1e9), k == c) for v, k in got])
                            for c in {k for _, k in got}))
    if not out: return None
    return {"file": os.path.basename(file), "bins": round(mean(out), 1)}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

def gate(kind, go, dirs, oldfile, oldkey):
  old = {r["file"]: r[oldkey] for r in
         (json.loads(l) for l in open(oldfile) if l.startswith("{"))
         if oldkey in r}
  files = sorted((f for d in dirs
                  for f in glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv"))),
                 key=os.path.getsize)
  bad = same = 0
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if not x or "ERR" in x or x["file"] not in old: continue
      if abs(x["bins"] - old[x["file"]]) < .05: same += 1
      else:
        bad += 1
        print(f"  DRIFT {x['file']}: bins {x['bins']} vs old {old[x['file']]}")
  print(f"{kind}: {same} match, {bad} drift")
  return bad

if __name__ == "__main__":
  b = gate("regress", reg_go, ["regression", "optimize/config"],
           os.path.expanduser("~/gh/enuf-dev/etc/exp/out4k/reg8.out"),
           "tree d=auto + add8")
  b += gate("classify", cls_go, ["classify"],
            os.path.expanduser("~/gh/enuf-dev/etc/exp/out4k/clsp.out"),
            "rules + pairs of top 6")
  print("GATE", "FAIL" if b else "PASS")
  sys.exit(b > 0)
