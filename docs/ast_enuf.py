#!/usr/bin/env python3
"Parse enuf.py; emit JSON of defs, sections, call edges, layers."
import ast, json, re, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "enuf.py"
src = open(SRC).read()
lines = src.split("\n")

# section banners: "# -- Name ----"
sections = []
for i, l in enumerate(lines, 1):
  if m := re.match(r"# -- (.+?) -+$", l): sections.append((i, m.group(1).strip()))
def section_of(ln):
  out = "Setup"
  for i, name in sections:
    if i <= ln: out = name
  return out

tree = ast.parse(src)
defs = {}          # name -> info

def sig_of(node):
  if isinstance(node, ast.FunctionDef):
    return f"def {node.name}({ast.unparse(node.args)})"
  return f"{node.targets[0].id} = lambda {ast.unparse(node.value.args)}: ..."

for node in tree.body:
  if isinstance(node, ast.FunctionDef):
    doc = ast.get_docstring(node) or ""
    defs[node.name] = dict(name=node.name, line=node.lineno,
      end=node.end_lineno, sig=sig_of(node), doc=doc,
      section=section_of(node.lineno), kind="def")
  elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda) \
       and isinstance(node.targets[0], ast.Name):
    defs[node.targets[0].id] = dict(name=node.targets[0].id,
      line=node.lineno, end=node.end_lineno, sig=sig_of(node), doc="",
      section=section_of(node.lineno), kind="lambda")
  elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) \
       and node.targets[0].id in ("Sym",):
    defs[node.targets[0].id] = dict(name=node.targets[0].id,
      line=node.lineno, end=node.end_lineno,
      sig=f"{node.targets[0].id} = {ast.unparse(node.value)}", doc="",
      section=section_of(node.lineno), kind="alias")

names = set(defs)
# call edges: who calls whom (walk each top-level def's whole subtree)
for node in tree.body:
  nm = getattr(node, "name", None) or (
       node.targets[0].id if isinstance(node, ast.Assign)
       and isinstance(node.targets[0], ast.Name) else None)
  if nm not in defs: continue
  calls = set()
  for sub in ast.walk(node):
    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
      if sub.func.id in names: calls.add(sub.func.id)
    elif isinstance(sub, ast.Name) and sub.id in names and sub.id != nm:
      calls.add(sub.id)            # passed as a value (higher-order)
  calls.discard(nm)
  defs[nm]["calls"] = sorted(calls)

for d in defs.values(): d.setdefault("calls", [])
for d in defs.values():
  d["callers"] = sorted(k for k, v in defs.items() if d["name"] in v["calls"])

# topological layers: layer = 1 + max(layer of callees)
layer, seen = {}, set()
def lay(n, stack=()):
  if n in layer: return layer[n]
  if n in stack: return 0                       # recursion
  v = 0
  for c in defs[n]["calls"]:
    v = max(v, lay(c, stack + (n,)) + 1)
  layer[n] = v
  return v
for n in defs: lay(n)
for n, d in defs.items(): d["layer"] = layer[n]

# transitive reach
def reach(n, seen=None):
  seen = seen or set()
  for c in defs[n]["calls"]:
    if c not in seen:
      seen.add(c); reach(c, seen)
  return seen
for n, d in defs.items(): d["reach"] = sorted(reach(n))

# source text per def
for d in defs.values():
  d["src"] = "\n".join(lines[d["line"]-1 : d["end"]])

out = dict(file=SRC, nlines=len(lines), ndefs=len(defs),
           nedges=sum(len(d["calls"]) for d in defs.values()),
           nlayers=max(layer.values()) + 1,
           sections=[s for _, s in sections],
           defs=defs)
print(json.dumps(out, indent=1))
