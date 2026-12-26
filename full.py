#!/usr/bin/env -S python3 -B
"full : EXPERIMENT. rules (k=4, k=8; plain and z) vs forest, all files."
import glob, os, sys, time, multiprocessing
exec(open("abl.py").read().split("random.seed(1)")[0])
from classify import classify

class Lazy(dict):
  def __init__(i, tbl, bs, cols): i.t = {}; i.bs = bs; i.cols = cols
  def at(i, r):
    return [j for a, c in i.cols.items() for j in c
            if within(r[a], i.bs[j][1], i.bs[j][2])]
  def __getitem__(i, k): return i.t[k]

def go(file):
  try:
    t0 = time.time()
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs = list(xbins(tbl, 5)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    lazy = Lazy(tbl, bs, cols); idx = lazy.t
    y = lambda r: r[at]
    names = ["k4", "k4z", "k8", "k8z", "forest"]; out = {n: [] for n in names}
    for train, test in xval(tbl.rows, 5):
      train = train[:4000]                     # harness hands N
      rows = perClass([r for r in train if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = lazy.at(r)
      ks = [y(r) for r in rows]
      fns = dict(k4=learn(idx, rows, ks, len(bs), 4, "sum"),
                 k4z=learn(idx, rows, ks, len(bs), 4, "z"),
                 k8=learn(idx, rows, ks, len(bs), 8, "sum"),
                 k8z=learn(idx, rows, ks, len(bs), 8, "z"),
                 forest=classify(tbl, rows, None, 200))
      for n, fn in fns.items():
        got = [(fn(r), y(r)) for r in test]
        out[n] += [(mean(auc([(v.get(c, -1e9 if n != "forest" else 0),
                               k == c) for v, k in got])
                         for c in {k for _, k in got}),
                    mean(max(v, key=v.get) == k for v, k in got))]
    cells = [round(100 * mean(x[i] for x in out[n]))
             for n in names for i in (0, 1)]
    return (*cells, len(tbl.rows), round(time.time() - t0),
            os.path.basename(file))
  except Exception as e:
    return ("ERR", repr(e)[:60], os.path.basename(file))

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/classify/*.csv")),
                 key=os.path.getsize)
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(*x, flush=True)
