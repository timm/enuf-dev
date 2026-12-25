import os, sys, json
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from data import disty, Tbl, mean
from lib import csv
# two corpora: the regression tables, and the config tables from optimize
CORPORA = [("~/gh/tab-dev/cache/regression/", "~/gits/moot/regression/"),
           ("~/gh/tab-dev/cache/optimize/config/", "~/gits/moot/optimize/config/")]
out = {}
for cdir, sdir in CORPORA:
 C = os.path.expanduser(cdir)
 if not os.path.isdir(C): continue
 for name in sorted(os.listdir(C)):
  f = os.path.expanduser(f"{sdir}{name}.csv")
  if not os.path.exists(f): continue
  try:
    tbl = Tbl(csv(f)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1      # many goals: d2h
    if not multi and at is None: continue
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    ys = [y(r) for r in tbl.rows if multi or r[at] != "?"]; mu = mean(ys)
    base = mean(abs(v - mu) for v in ys)
  except Exception as e: print("skip", name, repr(e)[:40]); continue
  d = {}
  for arm in ("tabicl", "lgbm", "fornumall", "rmeansall", "pyall"):
    p = C + f"{name}/{arm}.csv"
    if os.path.exists(p):
      rows = [l.strip().split(",") for l in open(p)]
      if "mae" not in rows[0]: continue
      i = rows[0].index("mae")
      v = [float(r[i]) for r in rows[1:] if len(r) > i and r[i] not in ("", "nan")]
      if v: d[arm] = round(100 * (1 - mean(v) / base), 1)
  out[name + ".csv"] = d
json.dump(out, open(os.path.expanduser("~/tmp/rcache.json"), "w"))
q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
for arm in ("tabicl", "lgbm", "fornumall", "rmeansall", "pyall"):
  v = [d[arm] for d in out.values() if arm in d]
  print(f"{arm:10} n={len(v)} {q(v,25):6.1f} {q(v,50):6.1f} {q(v,75):6.1f}  min {min(v):.0f}")
