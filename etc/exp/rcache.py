import os, sys, json
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from data import Tbl, mean
from lib import csv
C = os.path.expanduser("~/gh/tab-dev/cache/regression/")
out = {}
for name in sorted(os.listdir(C)):
  f = os.path.expanduser(f"~/gits/moot/regression/{name}.csv")
  if not os.path.exists(f): continue
  try:
    tbl = Tbl(csv(f)); at = tbl.cols.klass
    ys = [r[at] for r in tbl.rows if r[at] != "?"]; mu = mean(ys)
    base = mean(abs(y - mu) for y in ys)
  except Exception as e: print("skip", name, repr(e)[:40]); continue
  d = {}
  for arm in ("tabicl", "lgbm", "fornumall", "rmeansall", "pyall"):
    p = C + f"{name}/{arm}.csv"
    if os.path.exists(p):
      rows = [l.strip().split(",") for l in open(p)]
      i = rows[0].index("mae")
      v = [float(r[i]) for r in rows[1:] if len(r) > i and r[i] not in ("", "nan")]
      if v: d[arm] = round(100 * (1 - mean(v) / base), 1)
  out[name + ".csv"] = d
json.dump(out, open(os.path.expanduser("~/tmp/rcache.json"), "w"))
q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
for arm in ("tabicl", "lgbm", "fornumall", "rmeansall", "pyall"):
  v = [d[arm] for d in out.values() if arm in d]
  print(f"{arm:10} n={len(v)} {q(v,25):6.1f} {q(v,50):6.1f} {q(v,75):6.1f}  min {min(v):.0f}")
