#!/usr/bin/env -S python3 -B
"""times2.py: seconds per data set for TabICL and LightGBM, on the
same protocol and the same single process as etc/exp/times.py.

One fold: fit on at most 4000 training rows, predict 1000 test rows.
Run under the venv that holds them:
  ~/.venvs/tabicl/bin/python etc/exp/times2.py tabicl|lgbm cls|reg [N]
"""
import glob, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from data import disty, Sym, Tbl
from lib import csv, xval

CELLS = int(os.getenv("CELLS", 250_000))
DEV = os.getenv("NN_DEVICE", "cpu")

def arm(who, cla):
  if who == "tabicl":
    from tabicl import TabICLClassifier, TabICLRegressor
    m = TabICLClassifier if cla else TabICLRegressor
    try:    return m(device=DEV, random_state=0)
    except TypeError: return m(device=DEV)
  from lightgbm import LGBMClassifier, LGBMRegressor
  m = LGBMClassifier if cla else LGBMRegressor
  return m(verbose=-1, random_state=0, n_jobs=1)

def go(file, cla, who):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  if cla:
    if at is None or type(tbl.cols.all[at]) is not Sym: return None
    y = lambda r: r[at]
  else:
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is Sym): return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
  keep = [r for r in tbl.rows if (r[at] if cla else y(r)) != "?"]
  if len(keep) < 20: return None
  wide = min(4000, len(keep) // 2) * len(tbl.cols.names)
  if wide > CELLS:
    return {"file": key(file), "SKIP": wide}
  nums = [a for a in tbl.cols.x if type(tbl.cols.all[a]) is not Sym]
  syms = [a for a in tbl.cols.x if type(tbl.cols.all[a]) is Sym]
  code = {}
  def X(rows):
    return np.array([[0.0 if r[a] == "?" else float(r[a]) for a in nums] +
                     [code.setdefault((a, r[a]), len(code)) for a in syms]
                     for r in rows], float)
  train, test = next(iter(xval(keep, 5)))
  train = train[:4000]; test = test[:1000]
  Xa, Xb = X(train), X(test)
  if cla:
    ya = [str(r[at]) for r in train]
    if len(set(ya)) < 2: return None
  else:
    ya = np.array([y(r) for r in train], float)
  t0 = time.time()
  m = arm(who, cla); m.fit(Xa, ya)
  (m.predict_proba if cla else m.predict)(Xb)
  return {"file": key(file), "rows": len(train),
          "cols": len(tbl.cols.names), who: round(time.time() - t0, 3)}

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
  who, mode = sys.argv[1], sys.argv[2]
  dirs = ["classify"] if mode == "cls" else ["regression", "optimize/config"]
  files = sorted(CLS if mode == "cls" else
                 [f for d in dirs
                  for f in glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv"))],
                 key=os.path.getsize)
  if len(sys.argv) > 3: files = files[:int(sys.argv[3])]
  for f in files:
    try: x = go(f, mode == "cls", who)
    except Exception as e: x = {"file": key(f), "ERR": repr(e)[:90]}
    if x: print(json.dumps(x), flush=True)
