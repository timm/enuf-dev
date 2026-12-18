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
    i.cols, i.protos, i.ks = Tbl([names]).cols, [], {}

  def add(i, row):                       # column stats see every row
    i.cols.all = [add(c, x) for c, x in zip(i.cols.all, row)]
    srow = scale(i.cols, row); proto = i.protos and i.near(srow)
    if not proto or i.odd(proto, srow): i.label(row, srow, proto)

  def dist(i, proto, srow):              # srow: a scaled row (enuf.scale)
    return min(distx(i.cols, srow, eg, scaled=True) for eg in proto.egs)

  def near(i, srow):
    return min(i.protos, key=lambda proto: i.dist(proto, srow))

  def odd(i, proto, srow):         # further than this prototype's usual row?
    d, old = i.dist(proto, srow), proto.seen
    proto.seen = add(old, d)
    return old[0] < 2 or d > mid(old)

  def label(i, row, srow, proto):              # the only use of the klass
    k = row[i.cols.klass]
    if proto and proto.klass == k:
      if len(proto.egs) < the.keep: 
        proto.egs += [row]
    else:
      proto = o(klass=k, egs=[row], ks={}, seen=Num()); i.protos += [proto]
    add(i.ks, k); add(proto.ks, k)

  def votes(i, row):                    # all vote; closer counts more
    n, out = sum(i.ks.values()), dict.fromkeys(i.ks, 0)
    srow = scale(i.cols, row)
    for proto in i.protos:
      w, m = 1 / (the.near + i.dist(proto, srow)) ** 2, sum(proto.ks.values())
      for k in out:
        prior = the.more * i.ks[k] / n
        out[k] += w * (proto.ks.get(k, 0) + prior) / (m + the.more)
    z = sum(out.values()); return {k: v / z for k, v in out.items()}

  def leaves(i): return i.protos
  def asked(i): return sum(i.ks.values())    # labels used so far

def main(f):                              # 5x2 cross-val: auc, % asked
  t = data(f); names = t.cols.names; got = []
  random.seed(the.seed)
  for _ in range(5):
    rows = shuffle(t.rows)
    for tr, te in ((rows[::2], rows[1::2]), (rows[1::2], rows[::2])):
      m = RDE1(names)
      for r in tr: m.add(r)
      ks = sorted(m.ks, key=str)
      at = m.cols.klass
      got += [(aucs([(ks.index(r[at]) if r[at] in ks else -1,
                      [m.votes(r)[k] for k in ks]) for r in te]),
               100 * m.asked() / len(tr), len(m.protos))]
  print("auc {:.0f} asked {:.0f}% protos {:.0f} ".format(*map(mean, zip(*got)))
        + f.split("/")[-1])

if __name__ == "__main__": [main(f) for f in sys.argv[1:]]
