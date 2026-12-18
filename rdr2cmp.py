#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""rdr2cmp: does asking about odd rows beat asking about any rows?
5x2 cross-val; every arm is scored at the same number of labels.
  rdr1  labels the first B rows        far   rdr2, asks when far
  coin  rdr2, asks on a coin toss      enuf  trained on the first B rows
usage: python3 -B rdr2cmp.py      (saves runs/rdr2.pkl)"""
import sys, random, glob, os, pickle
from collections import Counter
from time import time, strftime, localtime
from multiprocessing import Pool
from statistics import mean
import rdr1, rdr2
from enuf import the, data, clone, shuffle, classify

ROOT = os.path.expanduser("~/gits/moot/classify/**/")
CAP, CELLS, TEST, AT = 2000, 40000, 300, (10, 20, 50, 100, 200)
OLD = """analcatdata_authorship audiology anneal banknote-authentication car
blood-transfusion-service-center iris diabetes soybean spectrometer letter
primary.tumor vowel texture pendigits mfeat-morphological segment
MiceProtein""".split()

def path(s): return glob.glob(f"{ROOT}{s}.csv", recursive=True)[0]

def cells(s):
  with open(path(s), errors="ignore") as h:
    return h.readline().count(",") * min(CAP, sum(1 for _ in h))

def one(s):
  random.seed(the.seed); t = data(path(s)); at = t.cols.klass
  rows = [r for r in t.rows if r[at] != "?"]
  rows = shuffle(rows)[:CAP] if len(rows) > CAP else rows
  arms = ("rdr1", "far", "coin", "enuf", "max"); out = []
  for rep in range(5):
    random.seed(1000 + rep); p = shuffle(rows)
    for k in range(2):
      seed = rep * 2 + k + 1; random.seed(seed); tr = shuffle(p[1-k::2])
      te = p[k::2][:TEST]; tb = clone(t, tr); got = {a: {} for a in arms}
      acc = lambda g: 100 * mean(g(r) == r[at] for r in te)
      toss = random.Random(seed)
      for a, m in (("rdr1", rdr1.Rdr1(tb)), ("far", rdr2.Rdr2(tb)),
                   ("coin", rdr2.Rdr2(tb, lambda u: toss.random() < .5))):
        n = 0
        for r in tr:
          m.add(r); now = n + 1 if a == "rdr1" else m.asked
          if now != n and now in AT: got[a][now] = acc(m.guess)
          n = now
        got[a]["end"] = acc(m.guess); got[a]["asked"] = n / len(tr)
      for b in [b for b in AT if b <= len(tr)]:
        top = Counter(r[at] for r in tr[:b]).most_common(1)[0][0]
        got["max"][b] = acc(lambda r: top)
        random.seed(seed); got["enuf"][b] = acc(classify(clone(t, tr[:b])))
      out += [got]
  return s, dict(nk=len({r[at] for r in rows}), se="/se/" in path(s),
                 runs=out)

def run():
  W = {os.path.basename(f)[:-4] for f in glob.glob(f"{ROOT}*.csv",
                                                   recursive=True)}
  W = {s: cells(s) for s in W}
  W = {s: n for s, n in W.items() if n <= CELLS or s in OLD}
  todo = sorted(W, key=lambda s: -W[s]); tot = sum(W.values()); R = {}
  done, t0 = 0, time()
  with Pool(8) as pool:
    for s, v in pool.imap_unordered(one, todo, chunksize=1):
      R[s] = v; done += W[s]; eta = t0 + (time() - t0) * tot / done
      print(f"{len(R)}/{len(todo)} {done/tot:.0%} now "
            f"{strftime('%H:%M:%S')} eta "
            f"{strftime('%H:%M:%S', localtime(eta))}", flush=True)
  with open("runs/rdr2.pkl", "wb") as f: pickle.dump(R, f)
  print("DONE")

if __name__ == "__main__": run()
