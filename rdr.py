#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rdr : ripple-down rules, grown one oracle peek at a time, over enuf
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rdr.py file.csv ...      (classify sets; klass = "!")
import sys, random, pathlib
from collections import Counter
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "enuf"))
from enuf import o, the, data, mean, shuffle, binned, MISSING

TESTS, TRAIN, REPEATS = 3, 500, 20
RANGES  = True   # numeric tests: ranges (<=,>=), else one bin (==)
RESCORE = True   # rank tests again after each pick, else rank once

# -- Tests ----------------------------------------------------------------
# A test is (at, op, bin); a row here is its `binned` labels. Unknowns
# never pass, so a patch only fires on evidence.
def holds(test, u):
  at, op, b = test; v = u[at]
  if v == MISSING: return False
  return v <= b if op == "<=" else v >= b if op == ">=" else v == b

def fires(node, u): return all(holds(t, u) for t in node.tests)

# Score every test true of u: share of best covered minus share of rest
# covered (+1,+2 smooths small counts). One counting pass per column.
def scores(tbl, u, best, rest):
  B, R = len(best) + 2, len(rest) + 2
  for at, v in u.items():
    if v == MISSING: continue
    b, r = Counter(x[at] for x in best), Counter(x[at] for x in rest)
    def out(op, cut, p, n):
      return (p+1)/B - (n+1)/R, random.random(), (at, op, cut)
    if not RANGES or type(tbl.cols.all[at]) is dict:
      yield out("==", v, b[v], r[v])
    else:
      p = n = 0
      for cut in range(v): p += b[cut]; n += r[cut]
      for cut in range(v, the.cuts - 1):
        p += b[cut]; n += r[cut]; yield out("<=", cut, p, n)
      p = n = 0
      for cut in range(the.cuts - 1, 0, -1):
        p += b[cut]; n += r[cut]
        if cut <= v: yield out(">=", cut, p, n)

# -- Rules ----------------------------------------------------------------
# Rule `i` is (tests, klass, case[i]). `kids` holds the exception (True)
# and else (False) branches; `seen` the right rows waiting at each edge.
def Rule(tests, klass, case):
  return o(tests=tests, klass=klass, case=case,
           kids={True: None, False: None}, seen={True: [], False: []})

def walk(node):                          # -> fn(u) = fired, last, edge
  def go(u):
    n, fired = node, None
    while n:
      last, edge = n, fires(n, u)
      if edge: fired = n
      n = n.kids[edge]
    return fired, last, edge
  return go

def patch(tbl, u, case, best, rest):
  """Up to TESTS tests, all true of u, the first false of case. best =
  seen rows of u's klass, anywhere; rest = right rows at this edge."""
  if not any(r is case for r in rest): rest = rest + [case]
  tests, order = [], None
  while rest and len(tests) < TESTS:
    if RESCORE or not order:
      order = sorted(scores(tbl, u, best, rest), reverse=True)
    used = {at for at, _, _ in tests}
    for _, _, t in order:
      if (RESCORE or t[0] not in used) and (
         any(not holds(t, r) for r in rest) if tests else not holds(t, case)):
        break
    else: break
    tests += [t]
    best = [r for r in best if holds(t, r)]
    rest = [r for r in rest if holds(t, r)]
  return tests

def rdr(tbl, pairs):                     # pairs = (binned row, klass)
  (u, k), *pairs = pairs
  root, n, klasses = Rule([], k, u), 1, {k: [u]}
  root.seen[True] += [u]
  for u, k in pairs:
    fired, last, edge = walk(root)(u)
    here = last.seen[edge]
    if fired.klass == k: here += [u]     # right: remember it here
    elif tests := patch(tbl, u, fired.case, klasses.get(k, []), here):
      new = last.kids[edge] = Rule(tests, k, u); n += 1
      for r in here + [u]: new.seen[fires(new, r)] += [r]
      last.seen[edge] = []
    klasses.setdefault(k, []).append(u)
  return root, n

def show(tbl, node, lvl=0, word="if"):
  if not node: return
  s = " and ".join(f"{tbl.cols.names[at]} {op} bin{b}"
                   for at, op, b in node.tests) or "true"
  print("  " * lvl + f"{word} {s} then {node.klass}")
  show(tbl, node.kids[True],  lvl + 1, "except if")
  show(tbl, node.kids[False], lvl, "else if")

# -- Main -----------------------------------------------------------------
def main(files):
  for f in files:
    random.seed(the.seed)
    t = data(f); at = t.cols.klass; _, bins = binned(t)
    pairs = [(bins(r), r[at]) for r in t.rows if r[at] != "?"]
    acc, size, most = [], [], []
    for _ in range(REPEATS):
      ps = shuffle(pairs); cut = min(TRAIN, len(ps) // 2)
      root, n = rdr(t, ps[:cut]); test = ps[cut:]
      acc  += [mean(walk(root)(u)[0].klass == k for u, k in test)]
      ks = [k for _, k in test]
      most += [max(map(ks.count, set(ks))) / len(ks)]; size += [n]
    print(f"rdr {100*mean(acc):3.0f}  majority {100*mean(most):3.0f}  "
          f"rules {mean(size):4.0f}  {f.split('/')[-1]}", flush=True)
    if len(files) == 1: show(t, root)

if __name__ == "__main__": main(sys.argv[1:])
