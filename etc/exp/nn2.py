#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""nn2 : EXPERIMENT. TabICL and LightGBM inside OUR folds.

The old cache held an 80:20 split with every training row; our own
arms see 50:50 and a cap.  Joining the two tables compared learners
AND protocols at once.  This runs the two baselines under the one
protocol every arm now shares:

  5 repeats x 50:50 (lib.xval, 10 folds, the same seeds for all arms)
  train = min(TRAIN, train half)     -- what the harness hands over
  test  = min(1000,  test half), random
  classify: macro AUC.  regress: 100(1 - MAE/MAE of the train mean).

One arm per process: torch and lightgbm each bring their own OpenMP,
and importing both into one process deadlocks on macOS.

Usage: ~/.venvs/tabicl/bin/python nn2.py tabicl|lgbm cls|reg [TRAIN]
"""
import glob, json, os, random, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from data import disty, mean, Sym, Tbl
from lib import csv, xval
from stats import auc

TRAIN = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
DEV = os.getenv("NN_DEVICE", "mps")
# TabICL embeds the whole training set, so its bill is train rows x
# columns.  A few very wide sets (Bioresponse at 1777 columns) cost
# more than the rest of the corpus together; the old cache skipped
# them too.  Skip, and say so, rather than quietly sample them.
CELLS = int(os.getenv("CELLS", 700_000))

def arm(who, cla):
  "A fresh model: TabICL or LightGBM, classifier or regressor."
  if who == "tabicl":
    from tabicl import TabICLClassifier, TabICLRegressor
    m = TabICLClassifier if cla else TabICLRegressor
    try:    return m(device=DEV, random_state=0)
    except TypeError: return m(device=DEV)
  from lightgbm import LGBMClassifier, LGBMRegressor
  m = LGBMClassifier if cla else LGBMRegressor
  return m(verbose=-1, random_state=0, n_jobs=2)

def goal(tbl, cla):
  "The y this file asks for, or None if it asks for nothing we do."
  at = tbl.cols.klass
  if cla:
    return (at, None) if at is not None and type(tbl.cols.all[at]) is Sym \
           else (None, None)
  if at is not None and type(tbl.cols.all[at]) is Sym: return (None, None)
  if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
  if at is None and len(tbl.cols.y) > 1:        # many goals: collapse to d2h
    return (None, lambda r: disty(tbl, r))
  return (None, (lambda r: r[at])) if at is not None else (None, None)

def go(file, cla, who):
  tbl = Tbl(csv(file))
  wide = min(TRAIN, len(tbl.rows) // 2) * len(tbl.cols.names)
  if wide > CELLS:
    return {"file": key(file), "SKIP": f"{wide:,} cells"}
  at, y = goal(tbl, cla)
  if cla and at is None: return None
  if not cla and y is None: return None
  nums = [a for a in tbl.cols.x if type(tbl.cols.all[a]) is not Sym]
  syms = [a for a in tbl.cols.x if type(tbl.cols.all[a]) is Sym]
  code = {}                        # one integer per (column, symbol)
  def X(rows, fill=None):
    m = np.array([[np.nan if r[a] == "?" else r[a] for a in nums] +
                  [code.setdefault((a, r[a]), len(code)) for a in syms]
                  for r in rows], float)
    if fill is None:
      fill = np.nanmedian(m, axis=0) if len(m) else 0
      fill = np.where(np.isnan(fill), 0, fill)
    return np.where(np.isnan(m), fill, m), fill
  keep = [r for r in tbl.rows if (r[at] if cla else y(r)) != "?"]
  out, t0 = {}, time.time()
  for train, test in xval(keep, 5):
    train = train[:TRAIN]                            # harness hands N rows
    test = test[:1000]           # xval shuffled: same rows for all
    Xa, fill = X(train); Xb, _ = X(test, fill)
    if cla:
      ya = [str(r[at]) for r in train]; yb = [str(r[at]) for r in test]
      if len(set(ya)) < 2: continue
      if True:
        m = arm(who, True); m.fit(Xa, ya)
        p = m.predict_proba(Xb); ks = list(m.classes_)
        # A rare class can miss the train half entirely.  The model
        # cannot name what it never saw, so score it at zero rather
        # than drop the set: that is the cost of a 50:50 split.
        col = lambda c: ks.index(c) if c in ks else None
        out.setdefault(who, []).append(100 * mean(
          auc([(0.0 if i is None else p[j][i], yb[j] == c)
               for j in range(len(yb))])
          for c in set(yb) for i in [col(c)]))
    else:
      ya = np.array([y(r) for r in train], float)
      yb = np.array([y(r) for r in test], float)
      base = np.mean(np.abs(ya.mean() - yb)) + 1e-32
      if True:
        m = arm(who, False); m.fit(Xa, ya)
        out.setdefault(who, []).append(
          100 * (1 - np.mean(np.abs(m.predict(Xb) - yb)) / base))
  if not out: return None
  return {"file": key(file), "rows": len(tbl.rows),
          "train": min(TRAIN, len(keep) // 2), "secs": round(time.time() - t0),
          **{k: round(float(np.mean(v)), 1) for k, v in out.items()}}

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
  dirs = (["classify"] if mode == "cls" else ["regression", "optimize/config"])
  files = sorted(CLS if mode == "cls" else
                 [f for d in dirs
                  for f in glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv"))],
                 key=os.path.getsize)
  done = set()
  if os.getenv("RESUME"):          # a killed sweep keeps what it wrote
    for ln in open(os.environ["RESUME"]):
      if ln.startswith("{"): done.add(json.loads(ln)["file"])
  for f in files:
    if key(f) in done: continue
    random.seed(1)
    try:
      x = go(f, mode == "cls", who)
    except Exception as e:
      import traceback
      x = {"file": key(f), "ERR": traceback.format_exc()[-200:]}
    if x: print(json.dumps(x), flush=True)
