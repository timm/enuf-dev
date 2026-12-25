import os, statistics as st, sys, json
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from stats import rank
T = os.path.dirname(os.path.abspath(__file__)) + "/out96/"   # data with the code
load = lambda f: {r["file"]: r for r in map(json.loads, open(T + f)) if "ERR" not in r}
A, B = load("reg.out"), load("reg4.out"); S = load("regsk.out"); C = json.load(open(T + "rcache.json"))
ROWS = [("TabICL (cache)", C, "tabicl"), ("LightGBM (cache)", C, "lgbm"),
  ("enuf forest", A, "enuf forest"),
  ("rules: tree depth 2, then points per bin, top 8 attributes", B, "tree depth=2 + add top=8"),
  ("rules: points per bin, plus pairs of top 2 attributes", B, "add + pairs of top 2"),
  ("rules: points per bin, all attributes", B, "add top=all"),
  ("rules: points per bin, top 8 attributes", B, "add top=8"),
  ("rules: points per bin, top 4 attributes", B, "add top=4"),
  ("rules: points per bin, top 2 attributes", B, "add top=2"),
  ("rules: points per bin, top 1 attribute", B, "add top=1"),
  ("bands: 10 equal-count bands, blend of bands", A, "bands frq B=10 top=8 mix"),
  ("bands: 3 equal-count bands, best band only", A, "bands frq B=3 top=all best"),
  ("bands: width 2 sd (2 bands), blend of bands", A, "bands sd B=2 top=all mix"),
  ("bands: width 0.4 sd (10 bands), blend of bands", A, "bands sd B=10 top=all mix"),
  ("bin tree alone, depth 5", A, "bintree depth=5"),
  ] + [
  ("simple: " + k, S, k) for k in ("linear regression", "ridge regression",
   "nearest neighbours, k=5", "nearest neighbour, k=1",
   "one decision tree (CART), leaf>=5", "one decision tree (CART), depth 3")]
files = [f for f in A if f in B and f in S and all(k in C.get(f, {}) for k in ("tabicl", "lgbm"))]
V = {n: [src[f][k] for f in files] for n, src, k in ROWS}
R = rank({k: [-x for x in v] for k, v in V.items()})
q = lambda xs, p: sorted(xs)[len(xs) * p // 100]
mu = lambda xs: round(st.mean(xs))
sd = lambda xs: round(st.stdev(xs))
LO, HI, W = 0, 80, 40
x = lambda v: (min(HI, max(LO, v)) - LO) / (HI - LO) * W
clip = lambda v: min(HI, max(LO, v))
rows = sorted(((R[n], n, mu(v), sd(v)) for n, v in V.items()),
              key=lambda r: (r[0], -r[2]))
out = [r"""\documentclass[border=6pt]{standalone}
\usepackage{multirow,booktabs,xcolor}
\definecolor{bar}{HTML}{BCD8F6}\definecolor{dot}{HTML}{257DE0}
% \sco{lo}{mean}{hi}: a 40mm strip for scores 0..80
\newcommand{\sco}[3]{\makebox[40mm][l]{%
  \rlap{\color{black!12}\rule[.6ex]{40mm}{.3pt}}%
  \rlap{\hspace{#1mm}\color{bar}\rule[.25ex]{\dimexpr#3mm-#1mm}{.9ex}}%
  \rlap{\hspace{\dimexpr#2mm-.7ex}\color{dot}\rule[.05ex]{1.4ex}{1.3ex}}}}
\begin{document}
\begin{tabular}{clcl}
\toprule
rank & learner & mean $\pm$ sd & score, 0 \dotfill 80 \\
\midrule"""]
i = 0
while i < len(rows):
  g = [r for r in rows if r[0] == rows[i][0]]
  for j, (rk, k, m, d) in enumerate(g):
    lead = rf"\multirow{{{len(g)}}}{{*}}{{{rk}}}" if j == 0 else ""
    lo, hi = clip(m - d), clip(m + d)
    out += [rf"{lead} & {k.replace('>=', '$\\geq$')} & {m} $\pm$ {d} & \sco{{{x(lo):.1f}}}{{{x(m):.1f}}}{{{x(hi):.1f}}} \\"]
  i += len(g); out += [r"\midrule" if i < len(rows) else r"\bottomrule"]
out += [rf"""\multicolumn{{4}}{{l}}{{\footnotesize {len(files)} regression data sets, one numeric $y$ each. Score $= 100\,(1 - \mathrm{{MAE}} / \mathrm{{MAE}}$ of always guessing the training mean$)$.}}\\
\multicolumn{{4}}{{l}}{{\footnotesize Bar: mean $\pm$ one standard deviation; square: mean. Same rank: small effect (Cliff's delta) or not significant (KS).}}\\
\multicolumn{{4}}{{l}}{{\footnotesize Cache rows: 10 repeats, all training rows. Other rows: 5$\times$2 splits (10 folds), at most 1000 training rows.}}
\end{{tabular}}
\end{{document}}"""]
open(os.path.expanduser("~/gh/enuf-dev/docs/regrules.tex"), "w").write("\n".join(out) + "\n")
print(len(files), "files")
for r in rows: print(*r)
