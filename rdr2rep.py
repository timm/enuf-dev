#!/usr/bin/env -S python3 -B
"""rdr2rep: print the tables behind runs/rdr2.pkl (see rdr2cmp.py)."""
import pickle, random
from statistics import mean, median
R = pickle.load(open("runs/rdr2.pkl", "rb")); AT = (10, 20, 50, 100, 200)
def cliffs(x, y): return abs(sum((a > b) - (a < b) for a in x for b in y)) / len(x) / len(y)
def ks(x, y):
  F = lambda z, v: sum(a <= v for a in z) / len(z)
  return max(abs(F(x, v) - F(y, v)) for v in x + y) / ((len(x) + len(y)) / len(x) / len(y)) ** .5
def same(x, y): return abs(mean(x) - mean(y)) < .01 or cliffs(x, y) <= .195 or ks(x, y) <= 1.36
def ci(D):
  random.seed(1); q = sorted(mean(random.choices(D, k=len(D))) for _ in range(4000))
  return f"{mean(D):+5.1f} [{q[100]:+.1f},{q[3899]:+.1f}]"
def main():
  G = {"all": lambda v: 1, "2 SE": lambda v: v["se"], "2 non-SE": lambda v: v["nk"] == 2 and not v["se"],
       "3-6": lambda v: 2 < v["nk"] < 7, "7+": lambda v: v["nk"] > 6}
  arms = ("rdr1", "far", "coin", "enuf", "max")
  for g, f in G.items():
    S = [s for s in R if f(R[s])]; print(f"\n== {g}: {len(S)} sets")
    for b in AT:
      T = [s for s in S if all(b in r[a] for r in R[s]["runs"] for a in arms)]
      if len(T) < 5: print(f"  @{b}: only {len(T)} sets"); continue
      V = {a: {s: [r[a][b] for r in R[s]["runs"]] for s in T} for a in arms}
      def vs(a, c):
        w = [0, 0, 0]
        for s in T:
          x, y = V[a][s], V[c][s]; w[1 if same(x, y) else 0 if mean(x) > mean(y) else 2] += 1
        return f"{a} v {c} {w} " + ci([mean(V[a][s]) - mean(V[c][s]) for s in T])
      print(f"  @{b:3} ({len(T):3} sets) " + " ".join(f"{a} {mean(mean(V[a][s]) for s in T):.1f}" for a in arms),
            "|", vs("far", "rdr1"), "|", vs("far", "coin"), "|", vs("far", "enuf"))
    E = {a: [mean(r[a]["end"] for r in R[s]["runs"]) for s in S] for a in arms[:3]}
    K = {a: mean(mean(r[a]["asked"] for r in R[s]["runs"]) for s in S) for a in ("far", "coin")}
    print("  whole pool:", {a: round(mean(v), 1) for a, v in E.items()}, "share asked", {a: round(v, 2) for a, v in K.items()},
          "far-rdr1", ci([a - b for a, b in zip(E["far"], E["rdr1"])]), "far-coin", ci([a - b for a, b in zip(E["far"], E["coin"])]))

if __name__ == "__main__": main()
