#!/usr/bin/env -S python3 -B
"""rde2curverep: print the anytime curves. usage: python3 -B rde2curverep.py [in.pkl]"""
import sys, pickle
from statistics import mean
R = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "runs/rde2curve.pkl", "rb")); A = list(next(iter(R.values())))
W = len(R[next(iter(R))][A[0]][0]["win"])
def avg(a, f): return mean(mean(v) for s in R if (v := [x for x in map(f, R[s][a]) if x is not None]))
print(f"{len(R)} sets, 5 streams. AUC of the guesses made in each tenth of the stream (labels asked so far)")
print(f"{'':10}" + "".join(f"{f'{10*(j+1)}%':>11}" for j in range(W)) + f"{'whole':>8} {'cpu s':>7}")
for a in A:
  print(f"{a:10}" + "".join(f"{avg(a, lambda r: r['win'][j]):6.1f}({avg(a, lambda r: r['asked'][j]):2.0f}%)" for j in range(W))
        + f"{avg(a, lambda r: r['all']):8.1f} {sum(r['secs'] for s in R for r in R[s][a]):7.0f}")
