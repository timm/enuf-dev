#!/usr/bin/env -S python3 -B
"""groups.py: the local regression arms of docs/regrules.tex -- enuf
forest, and grouped rules -- one json line per data set, via
regress.regress and regress.rules (which composes bins.py).

Usage: python3 -B etc/exp/groups.py [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from classify import perClass
from data import disty, mean, Tbl
from lib import csv, xval
from regress import regress, rules

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    out = {}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train[:4000], 1000)
      test = test[:1000]
      fns = {"rules": rules(tbl, y, rows),
             "enuf forest": regress(tbl, y, rows, 1000)}
      mu = mean(y(r) for r in rows)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      for n, f in fns.items():
        out.setdefault(n, []).append(
          100 * (1 - mean(abs(f(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
