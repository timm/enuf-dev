import os, statistics as st, sys
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from stats import rank
T=os.path.dirname(os.path.abspath(__file__))+"/out10/"   # data lives with the code
C=os.path.expanduser("~/gh/tab-dev/cache/classify/")
def cached(name, arm):
  f=C+f"{name}/{arm}auc.csv"
  if not os.path.exists(f): return None
  rows=[l.strip().split(",") for l in open(f)]
  i=rows[0].index("macroauc")
  # 10 reps, to match the 5x2 the local arms get (the cache holds 20)
  v=[float(r[i]) for r in rows[1:11] if len(r)>i and r[i] not in ("","nan")]
  return 100*sum(v)/len(v) if v else None
rd=lambda f,i:{l.split()[-1][:-4]:int(l.split()[i]) for l in open(T+f) if not l.startswith("ERR")}
names=sorted(os.listdir(C))
D={"TabICL (cache)":{n:cached(n,"tabicl") for n in names},
   "LightGBM (cache)":{n:cached(n,"lgbm") for n in names},
   "enuf forest":rd("full.out",8),
   "rules, best bin, all attributes":rd("allp.out",0),
   "rules, best bin, top 4 attributes":rd("allp4.out",0)}
both=[n for n in names if all(d.get(n) is not None for d in D.values())]
V={k:[d[n] for n in both] for k,d in D.items()}
R=rank({k:[-x for x in v] for k,v in V.items()})
q=lambda xs,p: round(sorted(xs)[len(xs)*p//100])
mu=lambda xs: round(st.mean(xs))
sd=lambda xs: round(st.stdev(xs))
clip=lambda v: max(0, min(100, v))
W=40  # bar column width in mm for 0..100
x=lambda v: v/100*W
rows=[(R[k],k,mu(v),sd(v)) for k,v in V.items()]
rows.sort(key=lambda r:(r[0],-r[2]))
out=[r"""\documentclass[border=6pt]{standalone}
\usepackage{multirow,booktabs,xcolor}
\definecolor{bar}{HTML}{BCD8F6}\definecolor{dot}{HTML}{257DE0}
% \auc{lo}{mean}{hi}: a 40mm strip for AUC 0..100
\newcommand{\auc}[3]{\makebox[40mm][l]{%
  \rlap{\color{black!12}\rule[.6ex]{40mm}{.3pt}}%
  \rlap{\hspace{#1mm}\color{bar}\rule[.25ex]{\dimexpr#3mm-#1mm}{.9ex}}%
  \rlap{\hspace{\dimexpr#2mm-.7ex}\color{dot}\rule[.05ex]{1.4ex}{1.3ex}}}}
\begin{document}
\begin{tabular}{clcl}
\toprule
rank & learner & mean $\pm$ sd & AUC, 0 \dotfill 100 \\
\midrule"""]
i=0
while i<len(rows):
  g=[r for r in rows if r[0]==rows[i][0]]
  for j,(rk,k,m,d) in enumerate(g):
    lead=rf"\multirow{{{len(g)}}}{{*}}{{{rk}}}" if j==0 else ""
    lo,hi=clip(m-d),clip(m+d)
    out+=[rf"{lead} & {k} & {m} $\pm$ {d} & \auc{{{x(lo):.1f}}}{{{x(m):.1f}}}{{{x(hi):.1f}}} \\"]
  i+=len(g)
  out+=[r"\midrule" if i<len(rows) else r"\bottomrule"]
out+=[rf"""\multicolumn{{4}}{{l}}{{\footnotesize {len(both)} data sets. Bar: mean $\pm$ one standard deviation; square: mean.}}\\
\multicolumn{{4}}{{l}}{{\footnotesize Same rank: differ by a small effect (Cliff's delta) or not significantly (KS).}}
\end{{tabular}}
\end{{document}}"""]
open(os.path.expanduser("~/gh/enuf-dev/docs/rules.tex"),"w").write("\n".join(out)+"\n")
for r in rows: print(*r)
