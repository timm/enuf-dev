#!/usr/bin/env -S python3 -B
"""cls.py: every classification arm of docs/rules.tex, one json line
per data set.  Replaces the old full/allp/allp4/clsp drivers: the rule
arms now come from classify.rules (which composes bins.py).

Usage: python3 -B etc/exp/cls.py [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from classify import perClass, rules
from data import mean, Tbl
from lib import csv, xval
from stats import auc

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    y = lambda r: r[at]; out = {}
    for train, test in xval(tbl.rows, 5):
      rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      ks = [y(r) for r in rows]
      if len(set(ks)) < 2 or not test: continue
      fns = {"rules": rules(tbl, rows, y)}
      for n, f in fns.items():
        got = [(f(r), y(r)) for r in test]
        out.setdefault(n, []).append(100 * mean(
          auc([(v.get(c, -1e9), k == c) for v, k in got])
          for c in {k for _, k in got}))
    if not out: return None
    return {"file": key(file), "rows": len(tbl.rows),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": key(file), "ERR": repr(e)[:120]}

CLS = [l.strip() for l in
       open(os.path.expanduser("~/gh/enuf-dev/etc/exp/cls_sets.txt"))
       if l.strip()]              # notbad Table 3: 61 SE + 37 controls

CDIR = os.path.expanduser("~/gits/moot/classify/")

def key(f):
  """A name that is unique across the corpus.  Two classification sets
  can share a basename (se/defect/ant.csv and se/static/cooked/ant.csv),
  so those are keyed by their path under classify/; everything else keeps
  the basename the other output files already use."""
  return os.path.relpath(f, CDIR) if f.startswith(CDIR) else os.path.basename(f)

if __name__ == "__main__":
  files = sorted(CLS, key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
