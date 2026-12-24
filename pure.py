#!/usr/bin/env -S python3 -B
"pure : EXPERIMENT. split each class into m clumps; a short rule each."
import glob, os, sys, random, multiprocessing
exec(open("clump.py").read().split("def clumper(")[0])

def ruleFor(idx, me, notme, nb, top):
  "row -> z-score of the `top` bins where `me` beats `notme`."
  n = [0] * nb; m = [0] * nb
  for r in me:
    for b in idx[id(r)]: n[b] += 1; m[b] += 1
  for r in notme:
    for b in idx[id(r)]: n[b] += 1
  p = len(me) / (len(me) + len(notme))
  w = [(p * n[b] - m[b]) / len(me) for b in range(nb)]
  rule = {b: w[b] for b in sorted(range(nb), key=lambda b: w[b])[:top]}
  raw = lambda r: -sum(rule.get(b, 0) for b in idx[id(r)])
  st = adds(raw(r) for r in me + notme); s = sd(st) + 1e-32
  return lambda r: (raw(r) - st[1]) / s

def purer(tbl, idx, rows, y, nb, m, top):
  by = {}
  for r in rows: by.setdefault(y(r), []).append(r)
  fns = []
  for k, mine in by.items():
    notme = [r for r in rows if y(r) != k]
    gs = [mine] if m == 1 or len(mine) < 4 * m else \
         clumps(tbl, mine, max(4, 1 + len(mine) // m))
    fns += [(k, ruleFor(idx, g, notme, nb, top)) for g in gs if g]
  prior = {k: 1e-6 * len(v) / len(rows) for k, v in by.items()}
  def votes(r):
    out = {}
    for k, f in fns: out[k] = max(out.get(k, -1e9), f(r) + prior[k])
    return out
  return votes, len(fns) / len(by)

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
    fns = {"forest": classify(tbl, rows, None, 200)}
    for m in (1, 2, 4, 8):
      for top in (4, 8):
        n = f"{m} clumps/class k{top}"
        fns[n], g = purer(tbl, idx, rows, y, nb, m, top)
        ng.setdefault(n, []).append(g)
    for n, fn in fns.items():
      got = [(fn(r), y(r)) for r in test]
      out.setdefault(n, []).append(
        (mean(auc([(v.get(c, 0 if n == "forest" else -1e9), k == c)
                   for v, k in got]) for c in {k for _, k in got}),
         mean(max(v, key=v.get) == k for v, k in got)))
  return {n: [100 * mean(x[i] for x in v) for i in (0, 1)] +
             [mean(ng.get(n, [0]))] for n, v in out.items()}

if __name__ == "__main__":
  random.seed(2)
  quick = [l.split()[-1] for l in open(os.path.expanduser("~/tmp/full.out"))
           if int(l.split()[-2]) < 30 and int(l.split()[-3]) > 100]
  files = [os.path.expanduser("~/gits/moot/classify/") + f
           for f in random.sample(sorted(quick), 20)]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    res = pool.map(go, files)
  q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
  print(f"  {len(res)} files            auc q25 q50 q75 | acc q25 q50 q75"
        " | rules/class")
  for n in res[0]:
    a = [r[n][0] for r in res]; c = [r[n][1] for r in res]
    print(f"  {n:20} {q(a,25):5.0f} {q(a,50):3.0f} {q(a,75):3.0f} |"
          f" {q(c,25):7.0f} {q(c,50):3.0f} {q(c,75):3.0f} |"
          f" {q([r[n][2] for r in res], 50):5.1f}")
