#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""clsp : EXPERIMENT. pairs of bins, for classification.

Grouping the rows did nothing for classification (clsg): `profile`
already keeps one rule set per class, so the table already holds as
many theories as it has classes.  What it cannot hold is a
CONJUNCTION -- tic-tac-toe is won by three cells at once, and no sum
of single bins can say that.  The worst-tax sets this morning were
exactly that shape, so here each class also scores the (bin, bin)
cells of its strongest attributes.

Usage: python3 -B clsp.py [N]
"""
import glob, json, os, sys, multiprocessing
NB = int(os.getenv("NB", 5))
from itertools import combinations
exec(open(os.path.expanduser("~/gh/enuf-dev/prof2.py")).read()
     .split("\ndef go(file)")[0])

def paired(idx, rows, ks, bs, top=4, k=4):
  "Per class: best bin per attribute, plus the best (bin,bin) cells."
  N = len(rows); nb = len(bs); n = [0] * nb; m = {}; nk = {}
  for r, c in zip(rows, ks):
    nk[c] = nk.get(c, 0) + 1; mk = m.setdefault(c, [0] * nb)
    for b in idx[id(r)]: n[b] += 1; mk[b] += 1
  singles, order = {}, {}
  for c, mk in m.items():
    p = nk[c] / N; best = {}
    for b in range(nb):
      w = (p * n[b] - mk[b]) / nk[c]; a = bs[b][0]
      if a not in best or w < best[a][0]: best[a] = (w, b)
    singles[c] = {b: w for w, b in sorted(best.values())}
    order[c] = [bs[b][0] for _, b in sorted(best.values())][:top]
  # the cells: how much more often this class sits in BOTH bins than
  # its share of the rows would predict
  cells = {}
  for c in m:
    attrs = set(order[c]); pairs = {}
    cn, ck = {}, {}
    for r, kk in zip(rows, ks):
      mine = {bs[b][0]: b for b in idx[id(r)] if bs[b][0] in attrs}
      for a1, a2 in combinations(sorted(attrs), 2):
        if a1 in mine and a2 in mine:
          key = (mine[a1], mine[a2])
          cn[key] = cn.get(key, 0) + 1
          if kk == c: ck[key] = ck.get(key, 0) + 1
    p = nk[c] / N
    for key, cnt in cn.items():
      if cnt >= k:
        pairs[key] = (p * cnt - ck.get(key, 0)) / nk[c] * cnt / (cnt + k)
    cells[c] = pairs
  def raw(r):
    mine = idx[id(r)]; out = {}
    for c in singles:
      s = sum(singles[c].get(b, 0) for b in mine)
      attrs = set(order[c])
      mm = {bs[b][0]: b for b in mine if bs[b][0] in attrs}
      for a1, a2 in combinations(sorted(attrs), 2):
        if a1 in mm and a2 in mm:
          s += cells[c].get((mm[a1], mm[a2]), 0)
      out[c] = -s
    return out
  stt = {c: adds(raw(r)[c] for r in rows) for c in singles}
  return lambda r: {c: (v - stt[c][1]) / (sd(stt[c]) + 1e-32) + 1e-6 * nk[c] / N
                    for c, v in raw(r).items()}

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs = list(xbins(tbl, NB)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    idx = {}; y = lambda r: r[at]; out = {}
    for train, test in xval(tbl.rows, 5):
      rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      ks = [y(r) for r in rows]
      if len(set(ks)) < 2: continue
      fns = {"rules all": profile(idx, rows, ks, bs)[0]}
      for t in (4, 6):
        fns[f"rules + pairs of top {t}"] = paired(idx, rows, ks, bs, t)
      for n, f in fns.items():
        got = [(f(r), y(r)) for r in test]
        out.setdefault(n, []).append(100 * mean(
          auc([(v.get(c, -1e9), k == c) for v, k in got])
          for c in {k for _, k in got}))
    if not out: return None
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{n: round(mean(v), 1) for n, v in out.items()}}
  except Exception as e:
    import traceback
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-150:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/classify/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
