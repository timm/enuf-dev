#!/usr/bin/env -S python3 -B
"""stopgate.py: threshold-grown tree, then ONE holdout check: keep the
tree only if it beats the flat model on 30% held-out train rows.
Two fits instead of pick()'s six.  Usage: python3 -B etc/exp/stopgate.py [N]"""
import glob, json, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev/etc/exp"))
import bins
from classify import perClass
from data import disty, mean, Tbl
from lib import csv, xval
from stoprule import grow

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None and len(tbl.cols.y) == 1: at = next(iter(tbl.cols.y))
    multi = at is None and len(tbl.cols.y) > 1
    if not multi and (at is None or type(tbl.cols.all[at]) is dict):
      return None
    y = (lambda r: disty(tbl, r)) if multi else (lambda r: r[at])
    cuts = 10 if len(tbl.rows) >= 500 else 5
    bs, at_ = bins.index(tbl, cuts)
    idx = {id(r): at_(r) for r in tbl.rows}
    out = {}
    for train, test in xval([r for r in tbl.rows if y(r) != "?"], 5):
      rows = perClass(train[:4000], 1000)
      test = test[:1000]
      ys = [y(r) for r in rows]
      o = bins.order(idx, rows, ys, bs)
      def mk(rs, yy):
        oo = bins.order(idx, rs, yy, bs) if len(rs) > 30 else o
        return bins.add(idx, rs, yy, bs, 8, oo)
      c = max(1, int(.7 * len(rows))); tr, va = rows[:c], rows[c:]
      if len(va) >= 10:
        err = lambda f: mean(abs(f(r) - y(r)) for r in va)
        deep = err(grow(idx, tr, [y(r) for r in tr], 1/16, mk, True))
        flat = err(mk(tr, [y(r) for r in tr]))
        f = grow(idx, rows, ys, 1/16, mk, True) if deep < flat else mk(rows, ys)
      else:
        f = mk(rows, ys)
      mu = mean(ys)
      base = mean(abs(mu - y(r)) for r in test) + 1e-32
      out.setdefault("gated a=1/16", []).append(
        100 * (1 - mean(abs(f(r) - y(r)) for r in test) / base))
    return {"file": os.path.basename(file),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/regression/*.csv"))
                 + glob.glob(os.path.expanduser("~/gits/moot/optimize/config/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
