#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""rdr3try: ways to close rdr2's AUC gap to enuf. rdr2 picks the rows;
every arm learns from just those rows, in that order.
 near  : rdr2's tree, but ALL leaves vote, weighted by closeness
 half  : 30 rdr trees, each sees a random half of the columns; votes added
 root  : same, but each sees a random sqrt(columns)
 rootnear: root's trees, each voting as in near
 enufOdd: enuf, given rdr2's rows
 enuf1 : enuf with 1 voter, random rows (how much is the voting worth?)
usage: python3 -B rdr3try.py    (5x2; saves runs/rdr3try.pkl)"""
import random, pickle
from collections import Counter
from time import time, strftime, localtime
from multiprocessing import Pool
from statistics import mean
import rdrauc as A
from rdrauc import (aucs, smooth, enufVotes, Grow, gap, weight, leaf, Leaf,
                    bins, add, mid, path, cells, CAP)
from rdr2 import Rdr2
from enuf import o, the, data, clone, shuffle
N = 30

def learn(t, m, u, k, w):              # rdr1.learn, on one tree's columns
  if not t.root: t.root = Leaf(k, u, {a: m.cols[a] for a in t.at})
  else:
    n = leaf(t.root, u)
    if n.klass == k: n.cols = {a: add(c, u[a]) for a, c in n.cols.items()}
    else:
      def score(a):
        c = m.cols[a]
        return (gap(n.cols[a], u[a]) * w[a],
                c.get(u[a], 0) if type(c) is dict else 0)
      a = max(t.at, key=score)
      if gap(n.cols[a], u[a]) > 0:
        old = None if type(n.cols[a]) is dict else mid(n.cols[a])
        n.no, n.yes = (o(**vars(n)),
                       Leaf(k, u, {a: m.cols[a] for a in t.at}))
        n.test = a, u[a], old
  n = leaf(t.root, u); vars(n).setdefault("ks", Counter())[k] += 1

def walk(n): return walk(n.yes) + walk(n.no) if n.test else [n]

def tree1(t, u, prior, w): return smooth(vars(leaf(t.root, u)).get("ks", {}), prior)

def near(t, u, prior, w):                  # closeness 1/(.05+gap)^2
  v, W = {}, sum(w[a] for a in t.at) or 1
  for n in t.leaves:
    d = sum(w[a] * gap(n.cols[a], u[a]) for a in t.at) / W
    s = 1 / (.05 + d) ** 2
    for k, x in smooth(vars(n).get("ks", {}), prior).items():
      v[k] = v.get(k, 0) + s * x
  z = sum(v.values()); return {k: x / z for k, x in v.items()}

def forest(trees, how, m, prior, w):
  for t in trees: t.leaves = walk(t.root)
  def votes(row):
    u, v = bins(m.cols, row), {}
    for t in trees:
      for k, x in how(t, u, prior, w).items(): v[k] = v.get(k, 0) + x
    return v, None
  return votes

def weights(m):
  return {a: weight(c, [b[a] for b in m.klasses.values()])
          for a, c in m.all.items()}

def one(s):
  r0 = OLD[s]; random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  names = sorted({r[at] for r in rows}, key=str)
  def auc(votes, te):
    out = []
    for r in te:
      v, _ = votes(r)
      out += [(names.index(r[at]), [v.get(k, 0) for k in names])]
    return aucs(out)
  res = dict(knee=[], all=[])
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      seed = rep*2 + k + 1; random.seed(seed); tr, te = shuffle(p[1-k::2]), p[k::2]
      if len({r[at] for r in te[:A.TEST]}) < 2: continue
      m = Grow(Rdr2(clone(t, tr))); X = list(m.m.cols); rnd = random.Random(seed)
      def T(n): return [o(root=None, at=rnd.sample(X, n)) for _ in range(N)]
      F = dict(one=[o(root=None, at=X)], half=T(max(1, (len(X)+1)//2)),
               root=T(max(1, round(len(X)**.5)))); odd = []
      def report(labels):
        pr, w = m.k, weights(m.m); g = {"rdr2": auc(m.votes, te)}
        for nm, f, h in (("same", "one", tree1), ("near", "one", near),
            ("half", "half", tree1), ("root", "root", tree1), ("rootnear", "root", near)):
          g[nm] = auc(forest(F[f], h, m.m, pr, w), te)
        random.seed(seed); g["enufOdd"] = auc(enufVotes(t, odd), te)
        old = the.trees if hasattr(the, "trees") else None
        if VOTERS:
          keep = vars(the)[VOTERS]; vars(the)[VOTERS] = 1; random.seed(seed)
          g["enuf1"] = auc(enufVotes(t, tr[:labels]), te); vars(the)[VOTERS] = keep
        g["labels"] = labels; return g
      at_k = None
      for r in tr:
        if not m.add(r): continue
        odd += [r]; u = bins(m.m.cols, r); w = weights(m.m)
        for f in F.values():
          for x in f: learn(x, m.m, u, r[at], w)
        if m.n == r0.k: at_k = report(m.n)
      end = report(len(tr)); res["knee"] += [at_k or end]; res["all"] += [end]
  return s, res

OLD = pickle.load(open("runs/rdrauc.pkl", "rb"))
VOTERS = next((k for k in ("trees", "voters", "forest", "many", "some", "ensemble") if k in vars(the)), None)
if __name__ == "__main__":
  print("voters setting:", VOTERS, vars(the))
  W = {s: cells(s) for s in OLD}; todo = sorted(W, key=lambda s: -W[s])
  R, done, t0, tot = {}, 0, time(), sum(W.values())
  with Pool(8) as pool:
    for s, v in pool.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]; eta = t0 + (time()-t0)*tot/done
      print(f"{len(R)}/{len(todo)} {done/tot:.0%} eta {strftime('%H:%M:%S', localtime(eta))}", flush=True)
  with open("runs/rdr3try.pkl", "wb") as f: pickle.dump(R, f)
  print("DONE")
