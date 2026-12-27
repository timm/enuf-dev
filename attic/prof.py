#!/usr/bin/env -S python3 -B
"prof : EXPERIMENT. per class, keep only the best bin of each attribute."
import os, sys, random, multiprocessing
exec(open("soft.py").read().split("def go(file)")[0])

def profile(idx, rows, ks, bs, neg=False):
  N = len(rows); nb = len(bs); n = [0] * nb; m = {}; nk = {}
  for r, k in zip(rows, ks):
    nk[k] = nk.get(k, 0) + 1; mk = m.setdefault(k, [0] * nb)
    for b in idx[id(r)]: n[b] += 1; mk[b] += 1
  rules = {}
  for k, mk in m.items():
    p = nk[k] / N; best = {}
    for b in range(nb):
      w = (p * n[b] - mk[b]) / nk[k]; a = bs[b][0]
      if a not in best or w < best[a][0]: best[a] = (w, b)
    rules[k] = {b: w for w, b in best.values() if w < 0 or not neg}
  raw = lambda r: {k: -sum(rule.get(b, 0) for b in idx[id(r)])
                   for k, rule in rules.items()}
  st = {k: adds(raw(r)[k] for r in rows) for k in rules}
  size = mean(len(r) for r in rules.values())
  return (lambda r: {k: (v - st[k][1]) / (sd(st[k]) + 1e-32) + 1e-6*nk[k]/N
                     for k, v in raw(r).items()}), size

def go(file):
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  bs = list(xbins(tbl, 5)); cols = {}; nb = len(bs)
  for i, (a, lo, hi) in enumerate(bs): cols.setdefault(a, []).append(i)
  idx = {id(r): [i for a, c in cols.items() for i in c
                 if within(r[a], bs[i][1], bs[i][2])] for r in tbl.rows}
  y = lambda r: r[at]; out = {}; ng = {}
  for train, test in xval(tbl.rows, 5):
    rows = perClass([r for r in train if y(r) != "?"], 200, y)
    test = [r for r in test[:1000] if y(r) != "?"]
    ks = [y(r) for r in rows]; hard = [{k: 1} for k in ks]
    fns = {"all bins": learnSoft(idx, rows, hard, nb, nb),
           "top 8 bins": learnSoft(idx, rows, hard, nb, 8)}
    ng["all bins"] = [nb]; ng["top 8 bins"] = [8]
    fns["best bin per attribute"], g = profile(idx, rows, ks, bs)
    ng.setdefault("best bin per attribute", []).append(g)
    for n, fn in fns.items():
      got = [(fn(r), y(r)) for r in test]
      out.setdefault(n, []).append(
        (mean(auc([(v.get(c, -1e9), k == c) for v, k in got])
              for c in {k for _, k in got}),
         mean(max(v, key=v.get) == k for v, k in got)))
  return {n: [100 * mean(x[i] for x in v) for i in (0, 1)] +
             [mean(ng[n])] for n, v in out.items()}

if __name__ == "__main__":
  random.seed(2)
  quick = [l.split()[-1] for l in open(os.path.expanduser("~/tmp/full.out"))
           if int(l.split()[-2]) < 30 and int(l.split()[-3]) > 100]
  files = [os.path.expanduser("~/gits/moot/classify/") + f
           for f in random.sample(sorted(quick), 20)]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    res = pool.map(go, files)
  q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
  print("                          auc q25 q50 q75 | acc q25 q50 q75 |"
        " bins per class (median)")
  for n in res[0]:
    a = [r[n][0] for r in res]; c = [r[n][1] for r in res]
    print(f"  {n:23} {q(a,25):5.0f} {q(a,50):3.0f} {q(a,75):3.0f} |"
          f" {q(c,25):7.0f} {q(c,50):3.0f} {q(c,75):3.0f} |"
          f" {q([r[n][2] for r in res], 50):5.0f}")
