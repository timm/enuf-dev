import json, os, sys
T = os.path.expanduser("~/tmp/")
def load(f):
  return {r["file"]: r for r in map(json.loads, open(T + f)) if "ERR" not in r}
A = load("reg.out"); B = load(sys.argv[1]) if len(sys.argv) > 1 else {}
C = json.load(open(T + "rcache.json"))
files = [f for f in A if (not B or f in B)]
q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
D = {}
for f in files:
  for src in (A, B):
    for k, v in src.get(f, {}).items():
      if k not in ("file", "rows"): D.setdefault(k, {})[f] = v
  for k, v in C.get(f, {}).items(): D.setdefault("cache " + k, {})[f] = v
print(len(files), "files")
S = sorted(((q(list(d.values()), 50), q(list(d.values()), 25),
             q(list(d.values()), 75), len(d), n) for n, d in D.items()),
           reverse=True)
pat = sys.argv[2:] 
for m, a, b, n, name in S:
  if not pat or any(p in name for p in pat): print(f"{a:6.1f} {m:6.1f} {b:6.1f} n={n:2} {name}")
