#!/usr/bin/env -S python3 -B
"""rde1linkrep: report runs/rde1link.pkl. usage: python3 -B rde1linkrep.py"""
import pickle
from statistics import mean, median, stdev
from rdetest import O
R = pickle.load(open("runs/rde1link.pkl", "rb")); A = list(next(iter(R.values())))
def col(s, a, j): return [x[j] for x in R[s][a]]
def wtl(x, y):
  d = mean(x) - mean(y); z = .35 * ((stdev(x)**2 + stdev(y)**2) / 2) ** .5
  return 1 if abs(d) <= z else 0 if d > 0 else 2
tot = lambda a, j: sum(sum(col(s, a, j)) for s in R)
print(f"{len(R)} sets, 5x2. w/t/l v Flat (= rde1) by .35 sd. calls/cpu: totals as a fraction of Flat's")
print(f"{'':8} {'auc end':>7} {'w/t/l':>9} {'knee':>6} {'w/t/l':>9} {'%asked':>7} {'calls tr':>9} {'calls te':>9} {'cpu tr':>7} {'cpu te':>7} {'cpu all':>8} {'med set':>8}")
for a in A:
  w1, w2 = [0, 0, 0], [0, 0, 0]
  for s in R: w1[wtl(col(s, a, 2), col(s, "Flat", 2))] += 1; w2[wtl(col(s, a, 0), col(s, "Flat", 0))] += 1
  med = median((sum(col(s, a, 7)) + sum(col(s, a, 8))) / max(1e-9, sum(col(s, "Flat", 7)) + sum(col(s, "Flat", 8))) for s in R)
  print(f"{a:8} {mean(mean(col(s, a, 2)) for s in R):7.1f} {'/'.join(map(str, w1)):>9} {mean(mean(col(s, a, 0)) for s in R):6.1f} {'/'.join(map(str, w2)):>9}"
        f" {mean(mean(col(s, a, 4)) for s in R):6.1f}% {tot(a, 5)/tot('Flat', 5):8.2f}x {tot(a, 6)/tot('Flat', 6):8.2f}x {tot(a, 7)/tot('Flat', 7):6.2f}x {tot(a, 8)/tot('Flat', 8):6.2f}x"
        f" {(tot(a, 7)+tot(a, 8))/(tot('Flat', 7)+tot('Flat', 8)):7.2f}x {med:7.2f}x")
print(f"\nFlat cpu secs: train {tot('Flat', 7):.0f} test {tot('Flat', 8):.0f}")
big = sorted(R, key=lambda s: -sum(col(s, "Flat", 7)) - sum(col(s, "Flat", 8)))[:6]
print("slowest sets, cpu secs (auc end):")
for s in big: print(f"  {s[:22]:22}", "  ".join(f"{a} {sum(col(s, a, 7)) + sum(col(s, a, 8)):5.1f} ({mean(col(s, a, 2)):4.1f})" for a in A))
