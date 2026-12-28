#!/usr/bin/env -S python3 -B
"""plan2.py: does plan want a best/rest contrast instead of its
continuous weigh?

plan scores a bin by the summed (d2h - mean) of the rows in it: every
labelled row votes by how good it is.  The alternative is to cut the
45 labels into a best group and a rest group and score a bin by how
over-represented best is in it -- which is exactly classify's
`wscore`, with "is this row good" standing in for a class.

Arms, all over the same 45 labels, same 5 bins, same referee:
  cont      the current weigh: sum of (d2h - mean)
  br        best = sqrt(n) best rows; score = share(best) - share(rest)
  br.half   as br, but best = the better half
  brw       as br, but scored by classify's wscore
  cent      centroid: best's mean d2h minus each row's, summed per bin
Each is pruned two ways: top-4 (what plan does) and eps=0.1.

Usage: python3 -B etc/exp/plan2.py [N]
"""
import glob, json, math, os, sys, multiprocessing
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from data import disty, mean, Tbl
from optimize import validate, win
from lib import csv, xval
from data import within, xbins

TOP, BINS, LABEL, CHECK, REPEATS = 4, 5, 45, 5, 20

def keep(w, how):
  "top-4, or everything at least eps of the strongest; lower is better."
  if not w: return w
  if how == "top": return sorted(w.items(), key=lambda z: z[1])[:TOP]
  big = max(abs(v) for v in w.values())
  return [(k, v) for k, v in sorted(w.items(), key=lambda z: z[1])
          if abs(v) >= .1 * big and v < 0]

def weighers(tbl, bins):
  "Each returns {bin: weight}, lower = better, from the labelled rows."
  def inside(lab):
    "id(row) -> the bins that row holds."
    return {id(r): [b for b in bins if within(r[b[0]], b[1], b[2])]
            for r in lab.rows}

  def cont(lab):
    w = {b: 0 for b in bins}
    ds = [(disty(lab, r), r) for r in lab.rows]; mu = mean(d for d, _ in ds)
    it = inside(lab)
    for d, r in ds:
      for b in it[id(r)]: w[b] += d - mu
    return w

  def split(lab, frac):
    "(best rows, rest rows) by d2h; frac picks how many are best."
    rs = sorted(lab.rows, key=lambda r: disty(lab, r))
    n = max(1, int(frac(len(rs))))
    return rs[:n], rs[n:]

  def contrast(lab, frac, kind):
    best, rest = split(lab, frac)
    nb, nr = len(best), len(rest)
    if not nr: return {b: 0 for b in bins}
    it = inside(lab); w = {}
    for b in bins:
      inb = sum(1 for r in best if b in it[id(r)])
      inr = sum(1 for r in rest if b in it[id(r)])
      if kind == "share": w[b] = -(inb / nb - inr / nr)
      else:                               # classify's wscore
        n = inb + inr
        w[b] = ((nb / (nb + nr)) * n - inb) / nb if n else 0
    return w

  def cent(lab):
    "Best's mean d2h, minus each row's; summed per bin."
    best, _ = split(lab, lambda n: math.sqrt(n))
    c = mean(disty(lab, r) for r in best)
    it = inside(lab); w = {b: 0 for b in bins}
    for r in lab.rows:                   # below best's centroid = good
      d = disty(lab, r) - c
      for b in it[id(r)]: w[b] += d
    return w

  return {"cont":    cont,
          "br":      lambda lab: contrast(lab, lambda n: math.sqrt(n), "share"),
          "br.half": lambda lab: contrast(lab, lambda n: n / 2, "share"),
          "brw":     lambda lab: contrast(lab, lambda n: math.sqrt(n), "w"),
          "cent":    cent}

def go(file):
  try:
    tbl = Tbl(csv(file))
    if not tbl.cols.y or len(tbl.rows) < 60: return None
    bins = list(xbins(tbl, BINS))
    oracle = win(tbl)
    score = lambda model, r: sum(v for b, v in model
                                 if within(r[b[0]], b[1], b[2]))
    ws = weighers(tbl, bins)
    out = {}
    for train, test in xval(tbl.rows, REPEATS):
      for nm, fn in ws.items():
        for how in ("top", "eps"):
          maker = lambda lab, fn=fn, how=how: keep(fn(lab), how)
          _, best = validate(tbl, train, test, maker, score, LABEL, CHECK)
          out.setdefault(f"{nm}.{how}", []).append(oracle(best))
    return {"file": os.path.basename(file), "rows": len(tbl.rows),
            **{k: round(mean(v)) for k, v in out.items()}}
  except Exception as e:
    return {"file": os.path.basename(file), "ERR": repr(e)[:120]}

if __name__ == "__main__":
  files = sorted(glob.glob(os.path.expanduser("~/gits/moot/optimize/*/*.csv")),
                 key=os.path.getsize)
  if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
  with multiprocessing.get_context("fork").Pool(8) as pool:
    for x in pool.imap_unordered(go, files):
      if x: print(json.dumps(x), flush=True)
