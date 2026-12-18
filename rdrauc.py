#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""rdrauc: the accuracy studies again, scored by AUC (aucs in tree.py:
each class v the rest, averaged by class size in the test rows).
A tree scores a row by its leaf: share of each klass among the labelled
rows that reached that leaf, smoothed by M rows of the klass priors.
enuf scores a row by its 30 voters' total votes per klass.
usage: python3 -B rdrauc.py      (5x2; saves runs/rdrauc.pkl)"""
import random, pickle, os, glob
from collections import Counter
from time import time, strftime, localtime
from multiprocessing import Pool
from statistics import mean
import rdr, rdr0, rdr1, rdr2
from tree import aucs
from rdr1 import Rdr1, Leaf, leaf, bins, empty, gap, weight, add, mid
from rdr2knee import knee, GRID
from rdr2stop import Stop
from rdr2cmp import path, cells, ROOT, CAP, CELLS, OLD, TEST
from enuf import o, the, data, clone, shuffle, capAndBin, some
M, FIX = 2, (10, 20, 25, 38, 50, 60, 100, 200)
MARKS = sorted({*GRID, *FIX})

class V(Rdr1):                  # rdr1 with parts switched off or on
  def __init__(i, tbl, weights=False, miss=1, sd=False):
    super().__init__(tbl); i.weights, i.miss, i.sd = weights, miss, sd
  def add(i, row):
    i.cols = {at: add(c, row[at]) for at, c in i.cols.items()}
    u, k = bins(i.cols, row), row[i.at]
    old = i.klasses.get(k) or empty(i.cols)
    i.all = {at: add(c, u[at]) for at, c in i.all.items()}
    i.klasses[k] = {at: add(c, u[at]) for at, c in old.items()}
    if i.root: i.learn(u, k)
    else: i.root = Leaf(k, u, i.cols)
  def gap(i, c, v):
    g = gap(c, v)
    if not i.sd or g == 0 or type(c) is dict: return g
    d = abs(v - mid(c)); n, _, m2 = c
    return d / (d + 1 + ((max(0, m2) / (n-1)) ** .5 if n > 1 else 0))
  def learn(i, u, k):
    n = leaf(i.root, u)
    if n.klass == k:
      n.cols = {at: add(c, u[at]) for at, c in n.cols.items()}; return
    n.bad = vars(n).get("bad", 0) + 1
    if n.bad < i.miss: return
    def score(at):
      c, g = i.cols[at], i.gap(n.cols[at], u[at])
      if i.weights:
        g *= weight(i.all[at], [b[at] for b in i.klasses.values()])
      return g, c.get(u[at], 0) if type(c) is dict else 0
    at = max(u, key=score)
    if gap(n.cols[at], u[at]) > 0:
      old = None if type(n.cols[at]) is dict else mid(n.cols[at])
      n.no, n.yes = o(**vars(n)), Leaf(k, u, n.cols); n.no.bad = 0
      n.test = at, u[at], old

class Grow:              # any rdr0/1/2, plus klass counts in each leaf
  def __init__(i, m, lib=rdr1): i.m, i.lib, i.n, i.k = m, lib, 0, Counter()
  def add(i, row):                                 # True if label used
    i.m.add(row); now = getattr(i.m, "asked", i.n + 1)
    if now == i.n: return False
    i.n = now; k = row[i.m.at]; i.k[k] += 1
    n = i.lib.leaf(i.m.root, i.lib.bins(i.m.cols, row))
    vars(n).setdefault("ks", Counter())[k] += 1
    return True
  def votes(i, row):
    n = i.lib.leaf(i.m.root, i.lib.bins(i.m.cols, row))
    return smooth(vars(n).get("ks", {}), i.k), n.klass

def smooth(c, prior):
  n, all = sum(c.values()), sum(prior.values())
  return {k: (c.get(k, 0) + M * p / all) / (n + M)
          for k, p in prior.items()}

def enufVotes(t, rows):                  # enuf.classify, minus its max
  y = lambda r: r[t.cols.klass]; tb = clone(t, rows)
  z, bs, B = capAndBin(tb, y, tb.rows, the.cap, y)
  def share(its):
    return {k: n/len(its) for k, n in Counter(k for _, k in its).items()}
  en = some(z, B, 4, share)
  def votes(row):
    v = {}
    for lf in en(bs(row)):
      for k, x in lf.items(): v[k] = v.get(k, 0) + x
    return v, max(v, key=v.get)
  return votes

def rdrVotes(t, rows, seed):                        # rdr.py, 8 inc bins
  rdr.RESCORE, at = False, t.cols.klass; the.cuts = 8; random.seed(seed)
  ad, label = rdr.incBins(clone(t, rows)); prior = Counter(r[at] for r in rows)
  root, _ = rdr.rdr(t, ((ad(r), r[at]) for r in rows)); go = rdr.walk(root)
  def votes(row):
    fired, last, edge = go(label(row))
    return smooth({fired.klass: len(last.parked[edge])}, prior), fired.klass
  return votes

def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  names = sorted({r[at] for r in rows}, key=str)
  def auc(votes, te):
    out = []
    for r in te:
      v, _ = votes(r); out += [(names.index(r[at]), [v.get(k, 0) for k in names])]
    return aucs(out)
  def acc(votes, te): return 100 * mean(votes(r)[1] == r[at] for r in te)
  F, out = [], []
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      seed = rep * 2 + k + 1; random.seed(seed)
      tr, te = shuffle(p[1-k::2]), p[k::2]
      if len({r[at] for r in te[:TEST]}) > 1: F += [(seed, tr, te)]
  if not F: return s, None
  for seed, tr, te in F:
    few, g = te[:TEST], o(all={}, acc={}, cut={}, asked=0, stop=None); out += [g]
    new = lambda: clone(t, tr); toss = random.Random(seed)
    grown = dict(rdr1=Grow(Rdr1(new())), rdr2=Grow(Stop(new())),
                 coin=Grow(rdr2.Rdr2(new(), lambda u: toss.random() < .5)))
    for a, m in grown.items():
      c = g.cut[a] = {}
      for r in tr:
        if not m.add(r): continue
        if m.n in MARKS or m.n < 10: c[m.n] = auc(m.votes, few)
        if a == "rdr2" and not g.stop and m.m.done(20):
          g.stop = m.n, auc(m.votes, few)
      c["end"] = auc(m.votes, few); c["n"] = m.n
      g.all[a] = auc(m.votes, te); g.acc[a] = acc(m.votes, te)
    g.stop = g.stop or (g.cut["rdr2"]["n"], g.cut["rdr2"]["end"])
    for a, m in dict(rdr0=Grow(rdr0.Rdr0(new()), rdr0), fixed=Grow(V(new())),
                     sd=Grow(V(new(), sd=True)), miss2=Grow(V(new(), miss=2)),
                     miss3=Grow(V(new(), miss=3))).items():
      for r in tr: m.add(r)
      g.all[a] = auc(m.votes, te)
    v = rdrVotes(new(), tr, seed); g.all["rdr"] = auc(v, te); g.acc["rdr"] = acc(v, te)
    the.cuts = 16; random.seed(seed); v = enufVotes(t, tr)
    g.all["enuf"] = auc(v, te); g.acc["enuf"] = acc(v, te); c = g.cut["enuf"] = {}
    for b in (10, 20, 38, 50, 100, 200):
      if b <= len(tr): random.seed(seed); c[b] = auc(enufVotes(t, tr[:b]), few)
  curve = {}
  for a in ("rdr1", "rdr2"):
    end = min(g.cut[a]["n"] for g in out); xs = [x for x in MARKS if x <= end]
    curve[a] = ({x: mean(g.cut[a][x] for g in out) for x in xs} if xs else
                {end: mean(g.cut[a].get(end, g.cut[a]["end"]) for g in out)})
  k = knee(curve["rdr2"]); at_k = {a: [] for a in ("rdr1", "rdr2", "enuf")}
  for seed, tr, te in F:
    for a, m in dict(rdr1=Grow(Rdr1(clone(t, tr))),
                     rdr2=Grow(rdr2.Rdr2(clone(t, tr)))).items():
      for r in tr:
        m.add(r)
        if m.n == k: break
      at_k[a] += [auc(m.votes, te)]
    random.seed(seed); at_k["enuf"] += [auc(enufVotes(t, tr[:k]), te)]
  return s, o(nk=len(names), se="/se/" in path(s), runs=out, curve=curve,
              k=k, k1=knee(curve["rdr1"]), knee=at_k)

if __name__ == "__main__":
  W = {os.path.basename(f)[:-4] for f in glob.glob(f"{ROOT}*.csv", recursive=True)}
  W = {s: cells(s) for s in W}
  W = {s: n for s, n in W.items() if n <= CELLS or s in OLD}
  todo = sorted(W, key=lambda s: -W[s]); tot = sum(W.values()); R = {}
  done, t0 = 0, time()
  with Pool(8) as pool:
    for s, v in pool.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]; eta = t0 + (time() - t0) * tot / done
      print(f"{len(R)}/{len(todo)} {done/tot:.0%} now {strftime('%H:%M:%S')}"
            f" eta {strftime('%H:%M:%S', localtime(eta))}", flush=True)
  with open("runs/rdrauc.pkl", "wb") as f: pickle.dump(R, f)
  print("DONE")
