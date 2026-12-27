import glob, json, os, sys, multiprocessing
exec(open(os.path.expanduser("~/gh/enuf-dev/prof2.py")).read().split("\ndef go(file)")[0])
def go(file):
  try:
    tbl = Tbl(csv(file)); at = tbl.cols.klass
    if at is None: return None
    y = lambda r: r[at]; out = {}
    for nb in (3, 5, 8, 12):
      bs = list(xbins(tbl, nb)); cols = {}
      for i,(a,lo,hi) in enumerate(bs): cols.setdefault(a,[]).append(i)
      at_ = lambda r, bs=bs, cols=cols: [i for a,c in cols.items() for i in c
                                         if within(r[a], bs[i][1], bs[i][2])]
      idx = {}
      for train, test in xval(tbl.rows, 5):
        rows = perClass([r for r in train[:4000] if y(r) != "?"], 200, y)
        test = [r for r in test[:1000] if y(r) != "?"]
        for r in rows+test:
          if id(r) not in idx: idx[id(r)] = at_(r)
        ks = [y(r) for r in rows]
        if len(set(ks)) < 2: continue
        for top,lbl in ((10**9,"all"),(8,"8"),(4,"4")):
          f = profile(idx, rows, ks, bs, top)[0]
          got = [(f(r), y(r)) for r in test]
          out.setdefault(f"b{nb} top={lbl}", []).append(100*mean(
            auc([(v.get(c,-1e9), k==c) for v,k in got]) for c in {k for _,k in got}))
    if not out: return None
    return {"file": os.path.basename(file), **{n: round(mean(v),1) for n,v in out.items()}}
  except Exception as e: return {"file": os.path.basename(file), "ERR": repr(e)[:80]}
if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/classify/*.csv")), key=os.path.getsize)
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
