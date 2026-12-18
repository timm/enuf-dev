#!/usr/bin/env -S python3 -B
"""rde2rep: report runs/rde2.pkl. usage: python3 -B rde2rep.py"""
import pickle
from statistics import mean, median, stdev
from rdetest import O
R = pickle.load(open("runs/rde2.pkl", "rb")); A = list(next(iter(R.values())))
GROUPS = {"ALL": lambda s: True, "2 non-SE": lambda s: O[s].nk == 2 and not O[s].se, "2 SE": lambda s: O[s].se,
          "3-6": lambda s: 3 <= O[s].nk <= 6, "7+": lambda s: O[s].nk >= 7}
def col(s, a, j): return [x[j] for x in R[s][a]]
def wtl(x, y):
  d = mean(x) - mean(y); z = .35 * ((stdev(x)**2 + stdev(y)**2) / 2) ** .5
  return 1 if abs(d) <= z else 0 if d > 0 else 2
cpu = {a: sum(sum(col(s, a, 4)) for s in R) for a in A}
print(f"{len(R)} sets, 5 shuffled streams each, prequential AUC. w/t/l v rde1 by .35 sd")
print(f"{'':8} {'auc':>5} {'w/t/l':>10} {'%asked':>7} {'items(med)':>11} {'dists/row':>10} {'cpu s':>7} {'v rde1':>7} {'#1':>4}")
best = {a: 0 for a in A}
for s in R: best[max(A, key=lambda a: mean(col(s, a, 0)))] += 1
for a in A:
  w = [0, 0, 0]
  for s in R: w[wtl(col(s, a, 0), col(s, "rde1", 0))] += 1
  dr = [mean(col(s, a, 3)) for s in R if col(s, a, 3)[0] is not None]
  print(f"{a:8} {mean(mean(col(s, a, 0)) for s in R):5.1f} {'/'.join(map(str, w)):>10} {mean(mean(col(s, a, 1)) for s in R):6.1f}%"
        f" {median(mean(col(s, a, 2)) for s in R):11.0f} {(f'{mean(dr):.1f}' if dr else '-'):>10} {cpu[a]:7.0f} {cpu[a]/cpu['rde1']:6.2f}x {best[a]:4}")
print("\nby group: auc @ %asked")
for g, f in GROUPS.items():
  ss = [s for s in R if f(s)]
  print(f"  {g:9} ({len(ss):3})", "  ".join(f"{a} {mean(mean(col(s, a, 0)) for s in ss):4.1f}@{mean(mean(col(s, a, 1)) for s in ss):2.0f}%" for a in A))
big = sorted(R, key=lambda s: -sum(col(s, "rde1", 4)))[:5]
print("\nslowest sets for rde1, cpu s:")
for s in big: print(f"  {s[:20]:20}", "  ".join(f"{a} {sum(col(s, a, 4)):6.1f}" for a in A))
