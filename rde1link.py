#!/usr/bin/env -S python3 -B
"""rde1link: index rde1's prototypes by who-replaced-whom (RDR style).
A new prototype hangs under the prototype it corrected. To find the
nearest: start at the root, step to the closest child while that is
closer, stop when none is. Approximate, like greedy search in HNSW.
 Link     : tree only for `near`; every prototype still votes
 LinkVote : tree for `near` and votes (only prototypes seen on the way)
Per run: (auc knee, protos knee, auc end, protos end, % asked,
          dist calls train, dist calls test, cpu train, cpu test).
usage: python3 -B rde1link.py      (5x2, 137 sets -> runs/rde1link.pkl)"""
import random, pickle
from time import time, process_time, strftime, localtime
from multiprocessing import Pool
from rdetest import O, cells, path, CAP, TEST, auc
from enuf import data, shuffle, scale
from rde1 import RDE1, the

class Flat(RDE1):                       # rde1, counting distance calls
  def __init__(i, names): super().__init__(names); i.calls = 0
  def dist(i, proto, srow): i.calls += len(proto.egs); return super().dist(proto, srow)

class Link(Flat):
  def __init__(i, names): super().__init__(names); i.root = None
  def label(i, row, srow, proto):
    n, old = len(i.protos), proto or None   # (proto may be the empty i.protos)
    super().label(row, srow, proto)
    if len(i.protos) > n:                         # a new prototype was made
      new = i.protos[-1]; new.kids = []
      if old: old.kids += [new]                   # it corrects `old`
      else: i.root = new
  def walk(i, srow):                    # -> nearest found, everything looked at
    d = {}
    def dist(p):
      if id(p) not in d: d[id(p)] = i.dist(p, srow)
      return d[id(p)]
    best, seen = i.root, [i.root]
    while best.kids:
      seen += best.kids; kid = min(best.kids, key=dist)
      if dist(kid) >= dist(best): break
      best = kid
    return best, seen
  def near(i, srow): return i.walk(srow)[0]

class Beam(Link):                      # keep the `width` best, expand all their kids
  width = 3
  def walk(i, srow):
    d = {}
    def dist(p):
      if id(p) not in d: d[id(p)] = i.dist(p, srow)
      return d[id(p)]
    beam, seen = [i.root], [i.root]
    while True:
      kids = [k for p in beam for k in p.kids if id(k) not in d]
      if not kids: break
      seen += kids
      new = sorted(beam + kids, key=dist)[:i.width]
      if dist(new[0]) >= dist(beam[0]) and all(id(p) in {id(q) for q in beam} for p in new): break
      beam = new
    i.last = d                          # distances worked out on the way
    return min(seen, key=dist), seen

class Beam5(Beam): width = 5

class BeamAll(Beam):                  # all vote; unvisited ones borrow the
  def votes(i, row):                  # distance of their nearest visited ancestor
    srow = scale(i.cols, row); i.walk(srow); near = i.last
    n, out, todo = sum(i.ks.values()), dict.fromkeys(i.ks, 0), [(i.root, near[id(i.root)])]
    while todo:
      proto, up = todo.pop(); dp = near.get(id(proto), up)
      w, m = 1 / (the.near + dp) ** 2, sum(proto.ks.values())
      for k in out: out[k] += w * (proto.ks.get(k, 0) + the.more * i.ks[k] / n) / (m + the.more)
      todo += [(kid, dp) for kid in proto.kids]
    z = sum(out.values()); return {k: v / z for k, v in out.items()}

class BeamVote(Beam):
  def votes(i, row):
    keep = i.protos; i.protos = i.walk(scale(i.cols, row))[1]
    try: return super().votes(row)
    finally: i.protos = keep

class LinkVote(Link):
  def votes(i, row):
    keep = i.protos; i.protos = i.walk(scale(i.cols, row))[1]
    try: return super().votes(row)
    finally: i.protos = keep

ARMS = (Flat, Link, LinkVote, Beam, Beam5, BeamVote, BeamAll)

def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  out = {A.__name__: [] for A in ARMS}
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      random.seed(rep*2 + k + 1); tr, te = shuffle(p[1-k::2]), p[k::2]
      if len({r[at] for r in te[:TEST]}) < 2: continue
      for A in ARMS:
        m, kn, was = A(t.cols.names), None, 0
        m.at = m.cols.klass; c0 = process_time()
        for r in tr:
          m.add(r); n = m.asked()
          if n == O[s].k != was:
            c1, calls = process_time(), m.calls
            kn = auc(m, te), len(m.protos)
            c0 += process_time() - c1; m.calls = calls   # don't bill the knee test
          was = n
        ctrain, calls_train = process_time() - c0, m.calls
        c0 = process_time(); e = auc(m, te), len(m.protos)
        out[A.__name__] += [(*(kn or e), *e, 100 * m.asked() / len(tr),
                             calls_train, m.calls - calls_train, ctrain, process_time() - c0)]
  return s, out

if __name__ == "__main__":
  todo = sorted(O, key=lambda s: -cells(s)); W = {s: cells(s) for s in todo}
  tot, done, R, t0, last = sum(W.values()), 0, {}, time(), 0
  with Pool(8) as p:
    for s, v in p.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]
      if time() - last > 110 or len(R) == len(todo):
        last = time(); eta = t0 + (time() - t0) * tot / done
        print(f"{strftime('%H:%M')} eta {strftime('%H:%M', localtime(eta))} ({len(R)}/{len(todo)})", flush=True)
  pickle.dump(R, open("runs/rde1link.pkl", "wb")); print("DONE")
