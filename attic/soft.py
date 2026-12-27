#!/usr/bin/env -S python3 -B
"soft : EXPERIMENT. rules learned from forest vote shares, not labels."
import glob, os, sys, random, multiprocessing
exec(open("abl.py").read().split("random.seed(1)")[0])
from classify import classify

def learnSoft(idx, rows, shares, nb, top):
  "As abl.learn (sum weights, z fix) but with soft class counts."
  N = len(rows); n = [0] * nb; m = {}; nk = {}
  for r, sh in zip(rows, shares):
    for b in idx[id(r)]: n[b] += 1
    for k, s in sh.items():
      nk[k] = nk.get(k, 0) + s
      mk = m.setdefault(k, [0] * nb)
      for b in idx[id(r)]: mk[b] += s
  rules = {}
  for k, mk in m.items():
    p = nk[k] / N
    w = [(p * n[b] - mk[b]) / nk[k] for b in range(nb)]
    rules[k] = {b: w[b] for b in sorted(range(nb), key=lambda b: w[b])[:top]}
  raw = lambda r: {k: -sum(rule.get(b, 0) for b in idx[id(r)])
                   for k, rule in rules.items()}
  st = {k: adds(raw(r)[k] for r in rows) for k in rules}
  return lambda r: {k: (v - st[k][1]) / (sd(st[k]) + 1e-32) + 1e-6 * nk[k] / N
                    for k, v in raw(r).items()}

def go(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  bs = list(xbins(tbl, 5)); cols = {}; nb = len(bs)
  for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
  idx = {id(r): [i for a, c in cols.items() for i in c
                 if within(r[a], bs[i][1], bs[i][2])] for r in tbl.rows}
  y = lambda r: r[at]; out = {}
  for train, test in xval(tbl.rows, 5):
    rows = perClass([r for r in train if y(r) != "?"], 200, y)
    test = [r for r in test[:1000] if y(r) != "?"]
    forest = classify(tbl, rows, None, 200)
    hard = [{y(r): 1} for r in rows]; soft = []
    for r in rows:
      v = forest(r); z = sum(v.values()) + 1e-32
      soft += [{k: x / z for k, x in v.items()}]
    fns = {"forest": forest}
    for name, t in (("k4", 4), ("k8", 8), ("all", nb)):
      fns[name + " label"] = learnSoft(idx, rows, hard, nb, t)
      fns[name + " soft"] = learnSoft(idx, rows, soft, nb, t)
    for n, fn in fns.items():
      got = [(fn(r), y(r)) for r in test]
      out.setdefault(n, []).append(
        (mean(auc([(v.get(c, 0 if n == "forest" else -1e9), k == c)
                   for v, k in got]) for c in {k for _, k in got}),
         mean(max(v, key=v.get) == k for v, k in got)))
  return {n: [100 * mean(x[i] for x in v) for i in (0, 1)]
          for n, v in out.items()}

if __name__ == "__main__":
  random.seed(2)
  quick = [l.split()[-1] for l in open(os.path.expanduser("~/tmp/full.out"))
           if int(l.split()[-2]) < 30 and int(l.split()[-3]) > 100]
  files = [os.path.expanduser("~/gits/moot/classify/") + f
           for f in random.sample(sorted(quick), 20)]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    res = pool.map(go, files)
  q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
  print(f"  {len(res)} files     auc q25 q50 q75 | acc q25 q50 q75")
  for n in res[0]:
    a = [r[n][0] for r in res]; c = [r[n][1] for r in res]
    print(f"  {n:10} {q(a,25):7.0f} {q(a,50):3.0f} {q(a,75):3.0f} |"
          f" {q(c,25):7.0f} {q(c,50):3.0f} {q(c,75):3.0f}")
