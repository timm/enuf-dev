#!/usr/bin/env -S python3 -B
"""rde1deltarep: report runs/rde1delta.pkl. usage: python3 -B rde1deltarep.py"""
import pickle
from statistics import mean, median, stdev
from rdetest import O
R = pickle.load(open("runs/rde1delta.pkl", "rb")); A = list(next(iter(R.values())))
GROUPS = {"2 non-SE": lambda s: O[s].nk == 2 and not O[s].se, "2 SE": lambda s: O[s].se,
          "3-6": lambda s: 3 <= O[s].nk <= 6, "7+": lambda s: O[s].nk >= 7}
def col(s, a, j): return [x[j] for x in R[s][a]]
def wtl(x, y):
  d = mean(x) - mean(y); z = .35 * ((stdev(x)**2 + stdev(y)**2) / 2) ** .5
  return 1 if abs(d) <= z else 0 if d > 0 else 2
print(f"{len(R)} sets, 5x2. z: ask if d > mid(seen) + z*sd(seen).  w/t/l v z0 by .35 sd")
print(f"{'':6} {'%asked':>7} {'(med)':>6} {'auc end':>8} {'w/t/l':>9} {'auc knee':>9} {'w/t/l':>9} {'reach knee':>11} {'protos med':>11}")
for a in A:
  ask = [mean(col(s, a, 4)) for s in R]
  e, w1 = [mean(col(s, a, 2)) for s in R], [0, 0, 0]
  kn, w2 = [mean(col(s, a, 0)) for s in R], [0, 0, 0]
  for s in R:
    w1[wtl(col(s, a, 2), col(s, "z0", 2))] += 1; w2[wtl(col(s, a, 0), col(s, "z0", 0))] += 1
  reach = 100 * mean(mean(col(s, a, 1)) for s in R)
  print(f"{a:6} {mean(ask):6.1f}% {median(ask):5.1f}% {mean(e):8.1f} {'/'.join(map(str, w1)):>9} {mean(kn):9.1f} {'/'.join(map(str, w2)):>9} {reach:10.0f}% {median(mean(col(s, a, 3)) for s in R):11.1f}")
print("\nauc end by group (sets):")
for g, f in GROUPS.items():
  ss = [s for s in R if f(s)]
  print(f"  {g:9} ({len(ss):2})", "  ".join(f"{a} {mean(mean(col(s, a, 2)) for s in ss):.1f}/{mean(mean(col(s, a, 4)) for s in ss):.0f}%" for a in A))
print("\nauc at knee by group (sets):")
for g, f in GROUPS.items():
  ss = [s for s in R if f(s)]
  print(f"  {g:9} ({len(ss):2})", "  ".join(f"{a} {mean(mean(col(s, a, 0)) for s in ss):.1f}" for a in A))
