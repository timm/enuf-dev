#!/usr/bin/env -S python3 -B
"""times.py: seconds per data set, per treatment, one fold's worth.

Train and predict once, on the protocol the tables use: at most 4000
training rows, 1000 test rows.  Single process, so the numbers are
cpu seconds a reader would see, not wall time behind a pool.

Usage: python3 -B etc/exp/times.py cls|reg [N]       (json per set)
"""
import glob, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from classify import perClass, rules as crules
from data import disty, mean, Sym, Tbl
from lib import csv, xval
from regress import rules as rrules

def clock(f):
  "Seconds to build a model and score the test rows."
  t0 = time.time(); g = f(); return g, time.time() - t0

def cls_go(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  if at is None: return None
  y = lambda r: r[at]
  train, test = next(iter(xval(tbl.rows, 5)))
  rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
  test = [r for r in test[:1000] if y(r) != "?"]
  if len(set(y(r) for r in rows)) < 2 or not test: return None
  out = {}
  for nm, mk in (("enuf rules", lambda: crules(tbl, rows, y)),):
    g, t = clock(mk)
    t0 = time.time()
    for r in test: g(r)
    out[nm] = round(t + time.time() - t0, 3)
  return {"file": key(file), "rows": len(rows),
          "cols": len(tbl.cols.names), **out}

def reg_go(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
  multi = at is None and len(tbl.cols.y) > 1
  if not multi and (at is None or type(tbl.cols.all[at]) is Sym): return None
  y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
  rows0 = [r for r in tbl.rows if y(r) != "?"]
  train, test = next(iter(xval(rows0, 5)))
  rows = perClass(train[:4000], 1000); test = test[:1000]
  out = {}
  for nm, mk in (("enuf rules", lambda: rrules(tbl, y, rows)),):
    g, t = clock(mk)
    t0 = time.time()
    for r in test: g(r)
    out[nm] = round(t + time.time() - t0, 3)
  return {"file": key(file), "rows": len(rows),
          "cols": len(tbl.cols.names), **out}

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
  mode = sys.argv[1]
  dirs = ["classify"] if mode == "cls" else ["regression", "optimize/config"]
  files = sorted(CLS if mode == "cls" else
                 [f for d in dirs
                  for f in glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv"))],
                 key=os.path.getsize)
  if len(sys.argv) > 2: files = files[:int(sys.argv[2])]
  for f in files:
    try:
      x = (cls_go if mode == "cls" else reg_go)(f)
    except Exception as e:
      x = {"file": key(f), "ERR": repr(e)[:100]}
    if x: print(json.dumps(x), flush=True)
