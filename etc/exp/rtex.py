import os, statistics as st, sys, json
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from stats import rank
# One protocol for every arm (see etc/exp/tex.py): the cached 80:20
# numbers are gone; nn2.py runs TabICL and LightGBM in OUR folds.
T = os.path.dirname(os.path.abspath(__file__)) + "/out4k/"
load = lambda f: {r["file"]: r for r in map(json.loads, open(T + f)) if "ERR" not in r}
D = load("groups.out")        # bins.py: group the rows, rules per group
jl = lambda f, k: {n: r[k] for n, r in load(f).items() if k in r}
C = {"tabicl": jl("tabicl_reg.out", "tabicl"), "lgbm": jl("lgbm_reg.out", "lgbm")}
ROWS = [("TabICL", C["tabicl"], None), ("LightGBM", C["lgbm"], None),
  ("enuf forest", D, "enuf forest"),
  ("enuf rules(regress)", D, "rules")]
files = [f for f in D if f in C["tabicl"] and f in C["lgbm"]
         and "enuf forest" in D[f] and "rules" in D[f]]
V = {n: [(src[f] if k is None else src[f][k]) for f in files]
     for n, src, k in ROWS}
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
rank & learner & score & \makebox[40mm][l]{0\dotfill 80} \\
\midrule"""]
i = 0
while i < len(rows):
  g = [r for r in rows if r[0] == rows[i][0]]
  for j, (rk, k, m, d) in enumerate(g):
    lead = rf"\multirow{{{len(g)}}}{{*}}{{{rk}}}" if j == 0 else ""
    lo, hi = clip(m - d), clip(m + d)
    out += [rf"{lead} & {k.replace('>=', '$\\geq$')} & {m} $\pm$ {d} & \sco{{{x(lo):.1f}}}{{{x(m):.1f}}}{{{x(hi):.1f}}} \\"]
  i += len(g); out += [r"\midrule" if i < len(rows) else r"\bottomrule"]
out += [rf"""\multicolumn{{4}}{{@{{}}p{{103mm}}@{{}}}}{{\footnotesize {len(files)} regression data sets, one numeric $y$ each. Score $= 100\,(1 - \mathrm{{MAE}} / \mathrm{{MAE}}$ of always guessing the training mean$)$. Bar: mean $\pm$ one standard deviation; square: mean. Same rank: small effect (Cliff's delta) or not significant (KS). All treatments share one protocol: 5$\times$2 splits (10 folds), at most 4000 training rows, the same 1000 test rows.}}
\end{{tabular}}
\end{{document}}"""]
open(os.path.expanduser("~/gh/enuf-dev/docs/regrules.tex"), "w").write("\n".join(out) + "\n")
print(len(files), "files")
for r in rows: print(*r)
