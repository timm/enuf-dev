#!/usr/bin/env -S python3 -B
"""rdr3rep: tables from runs/rdr3try.pkl. usage: python3 -B rdr3rep.py"""
import pickle
from statistics import mean, stdev
from rdrauc import *
from rdr2rep import same, ci
R = pickle.load(open("runs/rdr3try.pkl", "rb")); O = pickle.load(open("runs/rdrauc.pkl", "rb"))
G = {"2 non-SE": lambda r: r.nk==2 and not r.se, "SE": lambda r: r.se, "3-6": lambda r: 2<r.nk<7, "7+": lambda r: r.nk>6}
def cmp(a, b):
  d = mean(a)-mean(b); sd = ((stdev(a)**2+stdev(b)**2)/2)**.5 if len(a) > 1 else 0
  return 0 if abs(d) <= .35*sd else 1 if d > 0 else -1
for w in ("knee", "all"):
  V = {s: {**{a: [g[a] for g in r[w]] for a in r[w][0] if a != "labels"}, "enuf": O[s].knee["enuf"] if w == "knee" else [g.all["enuf"] for g in O[s].runs]} for s, r in R.items()}
  bad = [s for s in V if any(abs(x-y) > 1e-6 for x, y in zip(V[s]["same"], V[s]["rdr2"]))]
  old = [s for s in V if any(abs(x-y) > 1e-6 for x, y in zip(V[s]["rdr2"], O[s].knee["rdr2"] if w == "knee" else [g.all["rdr2"] for g in O[s].runs]))]
  print(f"\n## {w}: {len(V)} sets; rebuilt tree differs on {len(bad)}, rdr2 differs from last run on {len(old)} {old[:5]}")
  for a in ("enuf", "rdr2", "near", "half", "root", "rootnear", "enufOdd", "enuf1"):
    c = [cmp(v[a], v["enuf"]) for v in V.values()]
    st = [0 if same(v[a], v["enuf"]) else 1 if mean(v[a]) > mean(v["enuf"]) else -1 for v in V.values()]
    print(f"{a:9}{mean(mean(v[a]) for v in V.values()):5.1f}  v enuf {ci([mean(v[a])-mean(v['enuf']) for v in V.values()])} .35sd w/t/l {c.count(1)}/{c.count(0)}/{c.count(-1)} strict {st.count(1)}/{st.count(0)}/{st.count(-1)} |",
          " ".join(f"{g} {mean(mean(V[s][a])-mean(V[s]['enuf']) for s in V if f(O[s])):+.1f}" for g, f in G.items()))
