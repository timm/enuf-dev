import os, sys
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from stats import rank
T=os.path.expanduser("~/tmp/"); C=os.path.expanduser("~/gh/tab-dev/cache/classify/")
def cached(name, arm):
  f=C+f"{name}/{arm}auc.csv"
  if not os.path.exists(f): return None
  rows=[l.strip().split(",") for l in open(f)]
  i=rows[0].index("macroauc")
  v=[float(r[i]) for r in rows[1:] if len(r)>i and r[i] not in ("","nan")]
  return 100*sum(v)/len(v) if v else None
rd=lambda f,i:{l.split()[-1][:-4]:int(l.split()[i]) for l in open(T+f) if not l.startswith("ERR")}
names=sorted(os.listdir(C))
D={"TabICL (cache)":{n:cached(n,"tabicl") for n in names},
   "LightGBM (cache)":{n:cached(n,"lgbm") for n in names},
   "enuf forest":rd("full.out",8),
   "rules, best bin, all attributes":rd("allp.out",0),
   "rules, best bin, top 8 attributes":rd("allp8.out",0),
   "rules, best bin, top 4 attributes":rd("allp4.out",0),
   "rules, best bin, top 2 attributes":rd("allp2.out",0),
   "rules, best bin, top 1 attribute":rd("allp1.out",0)}
both=[n for n in names if all(d.get(n) is not None for d in D.values())]
V={k:[d[n] for n in both] for k,d in D.items()}
R=rank({k:[-x for x in v] for k,v in V.items()})
q=lambda xs,p: round(sorted(xs)[len(xs)*p//100])
W=40  # bar column width in mm for 50..100
x=lambda v: (v-50)/50*W
rows=[(R[k],k,q(v,25),q(v,50),q(v,75)) for k,v in V.items()]
rows.sort(key=lambda r:(r[0],-r[3]))
out=[r"""\documentclass[border=6pt]{standalone}
\usepackage{multirow,booktabs,xcolor}
\definecolor{bar}{HTML}{BCD8F6}\definecolor{dot}{HTML}{257DE0}
% \auc{q25}{median}{q75}: a 40mm strip for AUC 50..100
\newcommand{\auc}[3]{\makebox[40mm][l]{%
  \rlap{\color{black!12}\rule[.6ex]{40mm}{.3pt}}%
  \rlap{\hspace{#1mm}\color{bar}\rule[.25ex]{\dimexpr#3mm-#1mm}{.9ex}}%
  \rlap{\hspace{\dimexpr#2mm-.7ex}\color{dot}\rule[.05ex]{1.4ex}{1.3ex}}}}
\begin{document}
\begin{tabular}{clcl}
\toprule
rank & learner & q25 / med / q75 & AUC, 50 \dotfill 100 \\
\midrule"""]
i=0
while i<len(rows):
  g=[r for r in rows if r[0]==rows[i][0]]
  for j,(rk,k,a,b,c) in enumerate(g):
    lead=rf"\multirow{{{len(g)}}}{{*}}{{{rk}}}" if j==0 else ""
    out+=[rf"{lead} & {k} & {a} / {b} / {c} & \auc{{{x(a):.1f}}}{{{x(b):.1f}}}{{{x(c):.1f}}} \\"]
  i+=len(g)
  out+=[r"\midrule" if i<len(rows) else r"\bottomrule"]
out+=[rf"""\multicolumn{{4}}{{l}}{{\footnotesize {len(both)} data sets. Bar: 25th to 75th percentile; square: median.}}\\
\multicolumn{{4}}{{l}}{{\footnotesize Same rank: differ by a small effect (Cliff's delta) or not significantly (KS).}}
\end{{tabular}}
\end{{document}}"""]
open(os.path.expanduser("~/gh/enuf-dev/docs/rules.tex"),"w").write("\n".join(out)+"\n")
for r in rows: print(*r)
