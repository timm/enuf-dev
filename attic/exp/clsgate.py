#!/usr/bin/env -S python3 -B
"""clsgate.py: the stopgate rule on classification: threshold-grown
entropy tree vs flat pairs, one 30% holdout decides, per fold.
Usage: python3 -B etc/exp/clsgate.py [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev/etc/exp"))
import bins
from classify import perClass
from data import mean, Tbl
from lib import csv, xval
from stats import auc
from stoprule import grow

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs, at_ = bins.index(tbl, 5)
    idx = {id(r): at_(r) for r in tbl.rows}
    y = lambda r: r[at]; out = {}
    for train, test in xval(tbl.rows, 5):
      rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      ks = [y(r) for r in rows]
      if len(set(ks)) < 2 or not test: continue
      def mk(rs, kk):
        return bins.pairs(idx, rs, kk, bs, 6) if len(set(kk)) > 1 else \
               (lambda r, k0=kk[0]: {k0: 1.0})
      c = max(1, int(.7 * len(rows))); tr, va = rows[:c], rows[c:]
      kept = "flat"
      if len(va) >= 10 and len(set(y(r) for r in tr)) > 1:
        def score(f):                 # judge with the same metric we report
          got = [(f(r), y(r)) for r in va]
          return mean(auc([(v.get(c2, -1e9), k == c2) for v, k in got])
                      for c2 in {k for _, k in got})
        if score(grow(idx, tr, [y(r) for r in tr], 1/16, mk, False, leaf=20)) \
           > score(mk(tr, [y(r) for r in tr])): kept = "tree"
      f = grow(idx, rows, ks, 1/16, mk, False, leaf=20) if kept == "tree" \
          else mk(rows, ks)
      got = [(f(r), y(r)) for r in test]
      out.setdefault("gated", []).append(100 * mean(
        auc([(v.get(c2, -1e9), k == c2) for v, k in got])
        for c2 in {k for _, k in got}))
      out.setdefault("_tree", []).append(kept == "tree")
    if not out: return None
    return {"file": os.path.basename(file),
            "gated": round(mean(out["gated"]), 1),
            "treepct": round(100 * mean(out["_tree"]))}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/classify/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
