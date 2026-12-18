#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""rdr2stop: can rdr2 see its own knee, using only labels it paid for?
Before learning from each label, note if rdr2's guess was right. Curve =
% right over the last WIN labels. Stop at 1.5 * the knee of that curve.
Rivals: stop at a fixed number of labels; never stop.
usage: python3 -B rdr2stop.py      (5x2; saves runs/rdr2stop.pkl)"""
import random, pickle
from time import time
from multiprocessing import Pool
from statistics import mean, median
from rdr2 import Rdr2, leaf
from rdr2knee import knee
from rdr2rep import ci
from rdr2cmp import path, CAP, TEST
from enuf import the, data, clone, shuffle
FIX, WINS = (15, 25, 38, 50, 60, 100), (10, 20)

class Stop(Rdr2):
  def __init__(i, tbl): super().__init__(tbl); i.hits = []
  def label(i, u, k):
    if i.root: i.hits += [leaf(i.root, u).klass == k]
    super().label(u, k)
  def done(i, win):
    n = len(i.hits)
    if n < 1.5 * win: return False
    c = {j: 100 * mean(i.hits[j-win:j]) for j in range(win, n + 1)}
    return n >= 1.5 * knee(c)

def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows; out = []
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      seed = rep * 2 + k + 1; random.seed(seed); tr = shuffle(p[1-k::2])
      te = p[k::2][:TEST]; m = Stop(clone(t, tr)); got = {}; n = 0
      snap = lambda: (m.asked,
                      100 * mean(m.guess(r) == r[at] for r in te))
      for r in tr:
        m.add(r)
        if m.asked == n: continue
        n = m.asked
        if n in FIX: got[n] = snap()
        for w in WINS:
          if f"win{w}" not in got and m.done(w): got[f"win{w}"] = snap()
      got["end"] = snap()
      for h in (*FIX, *(f"win{w}" for w in WINS)):
        got.setdefault(h, got["end"])            # ran out of rows
      out += [got]
  return s, out

if __name__ == "__main__":
  K = pickle.load(open("runs/rdr2knee.pkl", "rb")); t0 = time()
  def rise(s): v = list(K[s]["curve"]["rdr2"].values()); return v[-1]-v[0]
  with Pool(8) as pool: R = dict(pool.imap_unordered(one, K, chunksize=1))
  with open("runs/rdr2stop.pkl", "wb") as f: pickle.dump(R, f)
  arms = (*FIX, *(f"win{w}" for w in WINS), "end")
  for lab, S in (("all", list(R)), ("has a knee", [s for s in R if rise(s) >= 5]),
                 ("no knee", [s for s in R if rise(s) < 5]),
                 ("knee > 40", [s for s in R if rise(s) >= 5 and K[s]["k"] > 40])):
    print(f"\n{lab}: {len(S)} sets")
    for a in arms:
      n = [mean(r[a][0] for r in R[s]) for s in S]
      v = {b: [mean(r[b][1] for r in R[s]) for s in S] for b in (a, "end", 38, 25)}
      print(f"  {a!s:6} labels mean {mean(n):5.1f} median {median(n):5.1f}  "
            f"acc {mean(v[a]):.1f}  v end {ci([x-y for x, y in zip(v[a], v['end'])])}"
            f"  v fixed38 {ci([x-y for x, y in zip(v[a], v[38])])}  v fixed25 {ci([x-y for x, y in zip(v[a], v[25])])}")
  T = [s for s in R if rise(s) >= 5]
  for w in WINS:
    x = [mean(r[f"win{w}"][0] for r in R[s]) for s in T]; y = [1.5 * K[s]["k"] for s in T]
    mx, my = mean(x), mean(y); cov = sum((a-mx)*(b-my) for a, b in zip(x, y))
    print(f"win{w}: correlation of stop point with 1.5*real knee", round(cov / (sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))**.5, 2),
          "stopped before real knee:", sum(a < K[s]["k"] for a, s in zip(x, T)), "of", len(T))
  print(f"{time()-t0:.0f}s")
