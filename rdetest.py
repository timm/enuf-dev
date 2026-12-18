#!/usr/bin/env -S python3 -B
"""rdetest: check rdr3.py's rungs v the old files; try rde.py on 10 SE sets.
usage: python3 -B rdetest.py rungs | rde | all | rde1      (same 5x2 splits as rdrauc.py)"""
import sys, random, pickle
from multiprocessing import Pool
from statistics import mean, stdev
import rdr3
from rdr3 import RDR0, RDR1, RDR2, RDR3, auc
from rde import RDE
from rdrauc import path, cells, CAP, TEST
from enuf import the, data, shuffle
class RDEall(RDE): pass          # (keep=3 is now in rde.the.keep)
T, O = (pickle.load(open(f"runs/{f}.pkl", "rb")) for f in ("rdr3try", "rdrauc"))
def one(job):
  s, arms = job; random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  out = {a.__name__: [] for a in arms}
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      random.seed(rep*2 + k + 1); tr, te = shuffle(p[1-k::2]), p[k::2]
      if len({r[at] for r in te[:TEST]}) < 2: continue
      for A in arms:
        m, kn, was = A(t.cols.names), None, 0
        if not hasattr(m, "at"): m.at = m.cols.klass         # RDE1 keeps it in its cols
        asked = lambda: m.asked() if callable(m.asked) else m.asked
        for r in tr:
          m.add(r)
          if asked() == O[s].k != was: kn = auc(m, te), len(m.leaves())
          was = asked()
        e = auc(m, te), len(m.leaves())
        out[A.__name__] += [(*(kn or e), *e, 100*asked()/len(tr))]
  return s, out
def wtl(a, b):
  d = mean(a) - mean(b); z = .35 * ((stdev(a)**2 + stdev(b)**2)/2)**.5
  return 0 if abs(d) <= z else 1 if d > 0 else 2
if __name__ == "__main__":
  if sys.argv[1] == "rungs":
    arms = (RDR0, RDR1, RDR2, RDR3)
    with Pool(8) as p: R = dict(p.imap_unordered(one, [(s, arms) for s in sorted(O, key=lambda s: -cells(s))], chunksize=1))
    for A, key in zip(arms, ("rdr0", "rdr1", "rdr2", "near")):
      old = {s: [g["near"] for g in T[s]["all"]] if key == "near" else [g.all[key] for g in O[s].runs] for s in R}
      off = {s: max(abs(a[2]-b) for a, b in zip(R[s][A.__name__], old[s])) for s in R}
      print(A.__name__, "same as old file on", sum(x < 1e-6 for x in off.values()), "of", len(R), "worst", sorted(((round(x, 3), s) for s, x in off.items()), reverse=True)[:3],
            "mean auc", round(mean(mean(a[2] for a in R[s][A.__name__]) for s in R), 1))
  elif sys.argv[1] == "rde1":                 # -> runs/rde1.pkl, for rdraucplot.py
    from rde1 import RDE1
    with Pool(8) as p: R = dict(p.imap_unordered(one, [(s, (RDE1,)) for s in sorted(O, key=lambda s: -cells(s))], chunksize=1))
    with open("runs/rde1.pkl", "wb") as f: pickle.dump(R, f)
    print("DONE")
  elif sys.argv[1] == "all":                  # -> runs/rde.pkl, for rdraucplot.py
    arms = (RDR0, RDR3, RDE)
    with Pool(8) as p: R = dict(p.imap_unordered(one, [(s, arms) for s in sorted(O, key=lambda s: -cells(s))], chunksize=1))
    with open("runs/rde.pkl", "wb") as f: pickle.dump(R, f)
    print("DONE")
  else:
    S = random.Random(1).sample(sorted(s for s in O if O[s].se), 10); arms = (RDR3, RDE, RDEall)
    with Pool(8) as p: R = dict(p.map(one, [(s, arms) for s in S], chunksize=1))
    for w, (a, n) in dict(knee=(0, 1), all=(2, 3)).items():
      print(f"\n{w:22}  enuf  RDR3   RDE RDEall | leaves/prototypes"); C = {}
      for s in sorted(S):
        e = O[s].knee["enuf"] if w == "knee" else [g.all["enuf"] for g in O[s].runs]
        V = {"enuf": e, **{k: [x[a] for x in v] for k, v in R[s].items()}}; C[s] = V
        print(f"{s[:18]+(' @'+str(O[s].k) if w=='knee' else ''):22}", " ".join(f"{mean(v):5.1f}" for v in V.values()), "|", " ".join(f"{mean(x[n] for x in v):5.1f}" for v in R[s].values()))
      print(f"{'mean':22}", " ".join(f"{mean(mean(C[s][k]) for s in S):5.1f}" for k in V), "|", " ".join(f"{mean(mean(x[n] for x in R[s][k]) for s in S):5.1f}" for k in R[S[0]]))
      for x, y in (("RDE", "RDR3"), ("RDE", "enuf"), ("RDE", "RDEall"), ("RDEall", "RDR3")):
        c = [wtl(C[s][x], C[s][y]) for s in S]; print(f"  {x} v {y} w/t/l {c.count(0+1)}/{c.count(0)}/{c.count(2)}")
    print("% asked", {k: round(mean(mean(x[4] for x in R[s][k]) for s in S), 1) for k in R[S[0]]})
