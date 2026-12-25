#!/usr/bin/env -S python3 -B
"""regsk : EXPERIMENT. standard simple regressors (scikit-learn), same
splits, same caps and same score as reg.py."""
import glob, json, os, sys, warnings, multiprocessing
import random
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import disty, mean, Tbl
from lib import csv, xval
from classify import perClass

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1:   # config: one goal
      at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1   # many goals: use d2h
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    out = {}
    nums = [a for a in tbl.cols.x if type(tbl.cols.all[a]) is not dict]
    syms = [(a, v) for a in tbl.cols.x if type(tbl.cols.all[a]) is dict
            for v in list(tbl.cols.all[a])[:30]]
    def X(rows, fill=None):
      m = np.array([[np.nan if r[a] == "?" else r[a] for a in nums] +
                    [float(r[a] == v) for a, v in syms] for r in rows], float)
      if fill is None:
        fill = np.nanmedian(m, axis=0) if len(m) else 0
        fill = np.where(np.isnan(fill), 0, fill)
      return np.where(np.isnan(m), fill, m), fill
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train, 1000)             # train: <=1000
      test = random.sample(test, min(1000, len(test)))  # test: 1000 random
      ys = np.array([y(r) for r in rows], float)
      yt = np.array([y(r) for r in test], float)
      Xa, fill = X(rows); Xb, _ = X(test, fill)
      base = np.mean(np.abs(ys.mean() - yt)) + 1e-32
      ms = {"linear regression": LinearRegression(),
            "ridge regression": make_pipeline(StandardScaler(), Ridge(1.0)),
            "nearest neighbours, k=5": make_pipeline(
              StandardScaler(), KNeighborsRegressor(min(5, len(rows)))),
            "nearest neighbour, k=1": make_pipeline(
              StandardScaler(), KNeighborsRegressor(1)),
            "one decision tree (CART), leaf>=5": DecisionTreeRegressor(
              min_samples_leaf=5, random_state=1),
            "one decision tree (CART), depth 3": DecisionTreeRegressor(
              max_depth=3, random_state=1)}
      for n, m in ms.items():
        m.fit(Xa, ys)
        out.setdefault(n, []).append(
          1 - np.mean(np.abs(m.predict(Xb) - yt)) / base)
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(100 * float(np.mean(v)), 1) for n, v in out.items()}}
  except Exception as e:
    import traceback
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-300:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
