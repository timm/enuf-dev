#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""clsg : EXPERIMENT. the reg8 idea, for classification.

In regression, cutting the rows into a few groups and fitting one small
rule set per group was worth +8 points.  Here the same move is tried on
`allp`'s model -- one best bin per attribute, per class -- with the
split chosen to drop the class entropy, and the depth picked on the
training rows alone.

Usage: python3 -B clsg.py [N]
"""
import glob, json, math, os, sys, multiprocessing
exec(open(os.path.expanduser("~/gh/enuf-dev/prof2.py")).read()
     .split("\ndef go(file)")[0])

def ent(ks):
  "Entropy of a list of class labels."
  n = len(ks); c = {}
  for k in ks: c[k] = c.get(k, 0) + 1
  return -sum(v / n * math.log(v / n + 1e-32) for v in c.values())

def grouped(idx, rows, ks, bs, depth, leafmaker, leaf=20):
  "Split on the bin that drops class entropy most; a model per group."
  def grow(items, d):
    n = len(items)
    end = lambda: ("leaf", leafmaker([r for r, _, _ in items],
                                     [k for _, _, k in items]))
    if d == 0 or n < 2 * leaf: return end()
    e0 = ent([k for _, _, k in items])
    cn = {}
    for _, b, _ in items:
      for x in b: cn[x] = cn.get(x, 0) + 1
    best, bb = 1e-9, None
    for b, c in cn.items():
      if leaf <= c <= n - leaf:
        yes = [k for _, s, k in items if b in s]
        no = [k for _, s, k in items if b not in s]
        g = e0 - (len(yes) * ent(yes) + len(no) * ent(no)) / n
        if g > best: best, bb = g, b
    if bb is None: return end()
    return (bb, grow([it for it in items if bb in it[1]], d - 1),
                grow([it for it in items if bb not in it[1]], d - 1))
  t = grow([(r, set(idx[id(r)]), k) for r, k in zip(rows, ks)], depth)
  def guess(r):
    node = t; mine = idx[id(r)]
    while node[0] != "leaf": node = node[1] if node[0] in mine else node[2]
    return node[1](r)
  return guess

def pick(idx, rows, ks, bs, mk, depths, leaf=20):
  "Choose a depth from the training rows alone: fit on 70%, score on 30%."
  n = len(rows); c = max(1, int(.7 * n))
  tr, va, ktr, kva = rows[:c], rows[c:], ks[:c], ks[c:]
  if len(va) < 10 or len(set(ktr)) < 2: return 0
  best, bd = None, depths[0]
  for d in depths:
    f = grouped(idx, tr, ktr, bs, d, mk, leaf) if d else mk(tr, ktr)
    a = mean(max(f(r), key=f(r).get) == k for r, k in zip(va, kva))
    if best is None or a > best: best, bd = a, d
  return bd

def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs = list(xbins(tbl, 5)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    idx = {}; y = lambda r: r[at]; out = {}
    for train, test in xval(tbl.rows, 5):
      train = train[:4000]
      rows = perClass([r for r in train if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      ks = [y(r) for r in rows]
      if len(set(ks)) < 2: continue
      mkall = lambda rs, kk: profile(idx, rs, kk, bs)[0]
      mk4 = lambda rs, kk: profile(idx, rs, kk, bs, 4)[0]
      fns = {"rules all": mkall(rows, ks), "rules top 4": mk4(rows, ks)}
      for d in (1, 2, 3):
        fns[f"groups d={d} + rules all"] = grouped(idx, rows, ks, bs, d, mkall)
      d = pick(idx, rows, ks, bs, mkall, (0, 1, 2, 3))
      fns["groups d=auto + rules all"] = (
        grouped(idx, rows, ks, bs, d, mkall) if d else mkall(rows, ks))
      out.setdefault("_depth", []).append(d)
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
    return {"file": os.path.basename(file), "ERR": traceback.format_exc()[-200:]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/classify/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
