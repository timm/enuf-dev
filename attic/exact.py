#!/usr/bin/env -S python3 -B
"exact : EXPERIMENT. index tree cut at depth 2,3,4 -> 4,8,16 clusters;"
" one short rule per cluster."
import glob, os, sys, random, multiprocessing
exec(open("soft.py").read().split("def go(file)")[0])
from classify import binned, distb

def halves(its, dist, depth):
  "Leaves of a tree split at the median distance to a random pole."
  if depth == 0 or len(its) < 4: return [its]
  pole = random.choice(its)[0]
  ds = [(dist(pole, it[0]), it) for it in its]
  cut = sorted(d for d, _ in ds)[len(ds) // 2]
  near = [it for d, it in ds if d < cut]
  far = [it for d, it in ds if d >= cut]
  if not near: return [its]
  return halves(near, dist, depth - 1) + halves(far, dist, depth - 1)

def clusterer(tbl, idx, rows, y, nb, depth, top):
  "Two readouts: best cluster's majority class; best cluster's shares."
  z, _, its = binned(tbl, rows, lambda r: r, 16)
  gs = [[r for _, r in g] for g in halves(its, distb(list(z.items())), depth)]
  gid = {}; share = {}
  for g, rs in enumerate(gs):
    n = {}
    for r in rs: gid[id(r)] = g; n[y(r)] = n.get(y(r), 0) + 1
    share[g] = {k: v / len(rs) for k, v in n.items()}
  fn = learnSoft(idx, rows, [{gid[id(r)]: 1} for r in rows], nb, top)
  def major(r):
    out = {}
    for g, v in fn(r).items():
      k = max(share[g], key=share[g].get); out[k] = max(out.get(k, -1e9), v)
    return out
  def shares(r):
    v = fn(r); return share[max(v, key=v.get)]
  return major, shares, len(gs)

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
    hard = [{y(r): 1} for r in rows]
    fns = {"forest": classify(tbl, rows, None, 200),
           "1 rule/class k4": learnSoft(idx, rows, hard, nb, 4),
           "1 rule/class k8": learnSoft(idx, rows, hard, nb, 8)}
    for depth in (2, 3, 4):
      for top in (4, 8):
        n = f"{2**depth:2} clusters k{top}"
        fns[n + " major"], fns[n + " share"], g = clusterer(
          tbl, idx, rows, y, nb, depth, top)
        ng.setdefault(n + " major", []).append(g)
        ng.setdefault(n + " share", []).append(g)
    for n, fn in fns.items():
      got = [(fn(r), y(r)) for r in test]
      lo = -1e9 if "major" in n or "rule" in n else 0
      out.setdefault(n, []).append(
        (mean(auc([(v.get(c, lo), k == c) for v, k in got])
              for c in {k for _, k in got}),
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
  print(f"  {len(res)} files               auc q25 q50 q75 |"
        " acc q25 q50 q75 | clusters")
  for n in res[0]:
    a = [r[n][0] for r in res]; c = [r[n][1] for r in res]
    print(f"  {n:23} {q(a,25):5.0f} {q(a,50):3.0f} {q(a,75):3.0f} |"
          f" {q(c,25):7.0f} {q(c,50):3.0f} {q(c,75):3.0f} |"
          f" {q([r[n][2] for r in res], 50):5.0f}")
