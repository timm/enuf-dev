#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""rdr2knee: growth curves for rdr1 and rdr2, scored by labels used. Then
rdr2, rdr1 and enuf all get the same k labels, k = the knee of rdr2.
The knee is the point furthest above the line joining the curve's ends
(plain label count). Curves rising under 5 points have no real knee.
usage: python3 -B rdr2knee.py      (saves runs/rdr2knee.pkl)"""
import random, pickle, os, glob
from collections import Counter
from time import time, strftime, localtime
from multiprocessing import Pool
from statistics import mean
import rdr1, rdr2
from rdr2cmp import path, cells, ROOT, CAP, CELLS, OLD, TEST
from enuf import the, data, clone, shuffle, classify
GRID = [round(10 * 10 ** (j / 10)) for j in range(21)]       # 10 .. 1000

def pav(ys):                        # nearest non-decreasing curve
  B = []
  for v in ys:
    B += [[v, 1]]
    while len(B) > 1 and B[-2][0] > B[-1][0]:
      v2, n2 = B.pop(); v1, n1 = B.pop()
      B += [[(v1*n1 + v2*n2) / (n1 + n2), n1 + n2]]
  return [v for v, n in B for _ in range(n)]

def knee(c):
  xs, ys = list(c), pav(list(c.values())); up = ys[-1] - ys[0]
  if len(xs) < 3 or up < 1: return xs[0]
  return max(zip(xs, ys), key=lambda p: (p[1] - ys[0]) / up
             - (p[0] - xs[0]) / (xs[-1] - xs[0]))[0]

def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows; F = []
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      seed = rep * 2 + k + 1; random.seed(seed)
      F += [(seed, shuffle(p[1-k::2]), p[k::2])]
  learner = dict(rdr1=rdr1.Rdr1, rdr2=rdr2.Rdr2)
  def used(m, n): return m.asked if hasattr(m, "asked") else n
  def acc(g, te): return 100 * mean(g(r) == r[at] for r in te)
  curve = {}
  for a, L in learner.items():
    runs = []
    for seed, tr, te in F:
      m, got, n = L(clone(t, tr)), {}, 0
      for j, r in enumerate(tr, 1):
        m.add(r); now = used(m, j)
        if now != n and (now in GRID or now < 10):
          got[now] = acc(m.guess, te[:TEST])
        n = now
      got[n] = acc(m.guess, te[:TEST]); runs += [(n, got)]
    end = min(n for n, _ in runs)
    marks = [g for g in GRID if g <= end] or [end]
    curve[a] = {g: mean(c[g] for _, c in runs) for g in marks}
  k = knee(curve["rdr2"]); R = {a: [] for a in ("rdr1","rdr2","enuf","max")}
  seen = []
  for seed, tr, te in F:
    tb = clone(t, tr)
    for a, L in learner.items():
      m = L(tb)
      for j, r in enumerate(tr, 1):
        m.add(r)
        if used(m, j) == k: break
      R[a] += [acc(m.guess, te)]
      if a == "rdr2": seen += [j]
    top = Counter(r[at] for r in tr[:k]).most_common(1)[0][0]
    R["max"] += [acc(lambda r: top, te)]
    random.seed(seed); R["enuf"] += [acc(classify(clone(t, tr[:k])), te)]
  return s, dict(nk=len({r[at] for r in rows}), se="/se/" in path(s), k=k,
                 k1=knee(curve["rdr1"]), seen=mean(seen), curve=curve, R=R)

if __name__ == "__main__":
  W = {os.path.basename(f)[:-4] for f in glob.glob(f"{ROOT}*.csv",
                                                   recursive=True)}
  W = {s: cells(s) for s in W}
  W = {s: n for s, n in W.items() if n <= CELLS or s in OLD}
  todo = sorted(W, key=lambda s: -W[s]); tot = sum(W.values()); R = {}
  done, t0 = 0, time()
  with Pool(8) as pool:
    for s, v in pool.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]; eta = t0 + (time() - t0) * tot / done
      print(f"{len(R)}/{len(todo)} {done/tot:.0%} now "
            f"{strftime('%H:%M:%S')} eta "
            f"{strftime('%H:%M:%S', localtime(eta))}", flush=True)
  with open("runs/rdr2knee.pkl", "wb") as f: pickle.dump(R, f)
  print("DONE")
