#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rde1 : ripple-down examples, on top of enuf. A prototype is a few real
# rows. Ask for labels only on odd rows. Wrong? Add a prototype.
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rde1.py file.csv ...
import sys
from enuf import *
from tree import aucs
the.__dict__.update(keep=3, more=2, near=.05)

class RDE1:
  def __init__(i, names):
    i.t, i.protos, i.ks, i.asked = Tbl([names]), [], {}, 0
    i.at = i.t.cols.klass

  def add(i, row):                       # column stats see every row
    i.t.cols.all = [add(c, x) for c, x in zip(i.t.cols.all, row)]
    if not i.protos or i.odd(row): i.label(row)

  def dist(i, p, row): return min(distx(i.t, row, eg) for eg in p.egs)
  def near(i, row): return min(i.protos, key=lambda p: i.dist(p, row))

  def odd(i, row):          # further than this prototype's usual row?
    p = i.near(row); d, old = i.dist(p, row), p.seen
    p.seen = add(old, d)
    return old[0] < 2 or d > mid(old)

  def label(i, row):                    # the only use of the klass
    k, i.asked = row[i.at], i.asked + 1
    p = i.protos and i.near(row)
    if p and p.klass == k:
      if len(p.egs) < the.keep: p.egs += [row]
    elif not p or i.dist(p, row) > 0:
      p = o(klass=k, egs=[row], ks={}, seen=Num()); i.protos += [p]
    add(i.ks, k); add(p.ks, k)

  def votes(i, row):                    # all vote; closer counts more
    n, out = sum(i.ks.values()), dict.fromkeys(i.ks, 0)
    for p in i.protos:
      w, m = 1 / (the.near + i.dist(p, row)) ** 2, sum(p.ks.values())
      for k in out:
        out[k] += w * (p.ks.get(k, 0) + the.more * i.ks[k] / n) / (m + the.more)
    z = sum(out.values()); return {k: v / z for k, v in out.items()}

  def leaves(i): return i.protos

def main(f):                              # 5x2 cross-val: auc, % asked
  t = data(f); names = t.cols.names; got = []
  random.seed(the.seed)
  for _ in range(5):
    rows = shuffle(t.rows)
    for tr, te in ((rows[::2], rows[1::2]), (rows[1::2], rows[::2])):
      m = RDE1(names)
      for r in tr: m.add(r)
      ks = sorted(m.ks, key=str)
      got += [(aucs([(ks.index(r[m.at]) if r[m.at] in ks else -1,
                      [m.votes(r)[k] for k in ks]) for r in te]),
               100 * m.asked / len(tr), len(m.protos))]
  print("auc {:.0f} asked {:.0f}% protos {:.0f} ".format(*map(mean, zip(*got)))
        + f.split("/")[-1])

if __name__ == "__main__": [main(f) for f in sys.argv[1:]]
