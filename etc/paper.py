#!/usr/bin/env -S python3 -B
"""paper.py: the pseudocode's signatures, held as data.

The paper (notbad's code1.tex, code2.tex) and this code promise each
other one thing: the paper's arguments come first, in order; cache or
factory extras (idx; rows, ys) may only trail.  This check fails the
build when either side drifts.  Update PAPER when the paper changes.

Usage: python3 -B etc/paper.py        (exits 1 on any drift)
"""
import ast, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAPER = {  # (file, function) -> the argument prefix the paper shows
  ("data.py",     "bin"):    ["tbl", "bins"],
  ("groups.py",   "enuf"):   ["tbl", "rows", "y"],
  ("groups.py",   "prune"):  ["w", "eps"],
  ("classify.py", "weigh"):  ["rows", "ys", "bs"],
  ("classify.py", "vote"):   ["w", "matched"],
  ("regress.py",  "group"):  ["rows", "ys", "rule", "bs"],
  ("regress.py",  "_group"): ["rows", "ys", "rule", "bs"],
  ("regress.py",  "weigh"):  ["rows", "ys", "bs"],
  ("regress.py",  "vote"):   ["w", "matched"],
  ("optimize.py", "weigh"):  ["rows", "ys", "bs"],
  ("optimize.py", "vote"):   ["w", "matched"],
  ("optimize.py", "changes"): ["plan", "tbl", "row"],
}

def args(file, fn):
  "The real argument names, or None if the function is gone."
  for n in ast.parse(open(os.path.join(ROOT, file)).read()).body:
    if isinstance(n, ast.FunctionDef) and n.name == fn:
      return [a.arg for a in n.args.args]

GONE = [  # retired spellings; a docstring or comment holding one
          # means a rename stopped halfway
  "weigh(idx", "vote(rows, ys, w", "groups.rules(", "data.index(",
  "grow(idx", "cut(items", "grouped"]

if __name__ == "__main__":
  bad = []
  for f in {f for f, _ in PAPER}:
    txt = open(os.path.join(ROOT, f)).read()
    for g in GONE:
      if g in txt: bad += [f"{f}: still says '{g}'"]
  for (f, fn), want in sorted(PAPER.items()):
    got = args(f, fn)
    if got is None:
      bad += [f"{f}: {fn}() is in the paper but not the code"]
    elif got[:len(want)] != want:
      bad += [f"{f}: {fn}({', '.join(got)}) -- paper says "
              f"({', '.join(want)}, ...)"]
  for b in bad: print("DRIFT", b)
  print(f"paper.py: {len(PAPER) - len(bad)} of {len(PAPER)} match")
  sys.exit(1 if bad else 0)
