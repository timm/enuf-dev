#!/usr/bin/env -S python3 -B
"allp : EXPERIMENT. best bin per attribute (all attributes), all files."
import glob, os, sys, multiprocessing
exec(open("prof2.py").read().split("\ndef go(file)")[0])
def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    bs = list(xbins(tbl, 5)); cols = {}
    for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
    at_ = lambda r: [i for a, c in cols.items() for i in c
                     if within(r[a], bs[i][1], bs[i][2])]
    idx = {}; y = lambda r: r[at]; out = []
    for train, test in xval(tbl.rows, 5):
      train = train[:4000]                     # harness hands N
      rows = perClass([r for r in train if y(r) != "?"], 200, y)
      test = [r for r in test[:1000] if y(r) != "?"]
      for r in rows + test:
        if id(r) not in idx: idx[id(r)] = at_(r)
      fn, _ = profile(idx, rows, [y(r) for r in rows], bs, 4)
      got = [(fn(r), y(r)) for r in test]
      out += [(mean(auc([(v.get(c, -1e9), k == c) for v, k in got])
                    for c in {k for _, k in got}),
               mean(max(v, key=v.get) == k for v, k in got))]
    return (round(100 * mean(x[0] for x in out)),
            round(100 * mean(x[1] for x in out)), os.path.basename(file))
  except Exception as e: return ("ERR", repr(e)[:50], os.path.basename(file))
if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/classify/*.csv")),
                 key=os.path.getsize)
  done = {l.split()[-1] for l in open(os.environ.get("ALLP",
          os.path.expanduser("~/gh/enuf-dev/etc/exp/out10/allp.out")))}
  files = [f for f in files if os.path.basename(f) in done]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(*x, flush=True)
