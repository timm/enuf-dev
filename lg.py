#!/usr/bin/env -S python3 -B
"lg : EXPERIMENT. LightGBM on the same 20 files, splits and row caps;"
" plus cached lgbm / tabicl auc from ~/gh/tab-dev/cache/classify."
import os, sys, random, warnings, multiprocessing
warnings.filterwarnings("ignore")
import numpy as np, lightgbm as lgb
from data import mean, Tbl, Sym
from stats import auc
from lib import csv, xval
from classify import perClass

def go(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass; y = lambda r: r[at]
  code = {a: {v: i for i, v in enumerate(tbl.cols.all[a])}
          for a in tbl.cols.x if type(tbl.cols.all[a]) is Sym}
  X = lambda rows: np.array([[np.nan if r[a] == "?" else
                              code[a][r[a]] if a in code else r[a]
                              for a in tbl.cols.x] for r in rows], float)
  cats = [i for i, a in enumerate(tbl.cols.x) if a in code]
  out = []
  for train, test in xval(tbl.rows, 5):
    rows = perClass([r for r in train if y(r) != "?"], 200, y)
    test = [r for r in test[:1000] if y(r) != "?"]
    m = lgb.LGBMClassifier(verbose=-1, n_jobs=1)
    m.fit(X(rows), [str(y(r)) for r in rows], categorical_feature=cats)
    P = m.predict_proba(X(test)); ks = list(m.classes_)
    got = [({k: p for k, p in zip(ks, ps)}, str(y(r)))
           for ps, r in zip(P, test)]
    out += [(mean(auc([(v.get(c, 0), k == c) for v, k in got])
                  for c in {k for _, k in got}),
             mean(max(v, key=v.get) == k for v, k in got))]
  return [100 * mean(x[i] for x in out) for i in (0, 1)]

def cached(name, arm):
  f = os.path.expanduser(f"~/gh/tab-dev/cache/classify/{name}/{arm}auc.csv")
  if not os.path.exists(f): return None
  rows = [l.strip().split(",") for l in open(f)]
  i = rows[0].index("macroauc")
  return 100 * mean(float(r[i]) for r in rows[1:] if r[i] not in ("", "nan"))

if __name__ == "__main__":
  random.seed(2)
  quick = [l.split()[-1] for l in open(os.path.expanduser("~/tmp/full.out"))
           if int(l.split()[-2]) < 30 and int(l.split()[-3]) > 100]
  names = random.sample(sorted(quick), 20)
  files = [os.path.expanduser("~/gits/moot/classify/") + f for f in names]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    res = pool.map(go, files)
  q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
  a = [r[0] for r in res]; c = [r[1] for r in res]
  print(f"lgbm same protocol: auc {q(a,25):.0f} {q(a,50):.0f} {q(a,75):.0f}"
        f" | acc {q(c,25):.0f} {q(c,50):.0f} {q(c,75):.0f}")
  for arm in ("lgbm", "tabicl", "hardeep", "nb"):
    v = [cached(n[:-4], arm) for n in names]
    miss = [n for n, x in zip(names, v) if x is None]
    v = [x for x in v if x is not None]
    print(f"cached {arm:8} n={len(v):2} auc {q(v,25):.0f} {q(v,50):.0f}"
          f" {q(v,75):.0f}  missing: {miss}")
  for n, r in zip(names, res): print(f"  {r[0]:4.0f} {r[1]:4.0f} {n}")
