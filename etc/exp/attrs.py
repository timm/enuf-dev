"""attrs.py: how many attributes does one prediction touch, and what
fraction of the table is that?  optimize counts attributes REWRITTEN;
the predictors count the distinct attributes of the containers a row
matched -- what you would have to read to justify the answer.
Usage: python3 -B etc/exp/attrs.py"""

import glob, json, os, sys, statistics as st
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
import groups
from classify import perClass, weigh as cweigh, vote as cvote
from data import adds, clone, disty, mean, Sym, Tbl
from lib import csv, xval
from regress import weigh as rweigh, vote as rvote
from groups import xbins, within
import optimize as O

CDIR = os.path.expanduser("~/gits/moot/classify/")

def key(f):
  "Matches the keys in the .out files: classify sets repeat basenames."
  return os.path.relpath(f, CDIR) if f.startswith(CDIR) else os.path.basename(f)

def opt():
  v=[]
  for f in sorted(glob.glob(os.path.expanduser("~/gits/moot/optimize/*/*.csv")),
                  key=os.path.getsize):
    try:
      tbl=Tbl(csv(f))
      if not tbl.cols.y or len(tbl.rows)<60: continue
      bins=list(xbins(tbl,5)); per=[]
      for train,test in list(xval(tbl.rows,5))[:4]:
        lab=clone(tbl,train[:45]); p=O.plan(bins,lab,.1,12)
        for r in test[:200]:
          new=O.changes(p,lab,r)
          per.append(sum(1 for a,b in zip(r,new) if a!=b))
      if per: v.append((mean(per), len(tbl.cols.x), key(f)))
    except Exception: pass
  return v

def reg():
  v=[]
  for d in ("regression","optimize/config"):
    for f in sorted(glob.glob(os.path.expanduser(f"~/gits/moot/{d}/*.csv")),
                    key=os.path.getsize):
      try:
        tbl=Tbl(csv(f)); at=tbl.cols.klass
        if at is None and len(tbl.cols.y)==1: at=next(iter(tbl.cols.y))
        multi = at is None and len(tbl.cols.y)>1
        if not multi and (at is None or type(tbl.cols.all[at]) is dict): continue
        y=(lambda r: disty(tbl,r)) if multi else (lambda r: r[at])
        cuts=10 if len(tbl.rows)>=500 else 5
        bs,at_=groups.index(tbl,cuts); idx={id(r):at_(r) for r in tbl.rows}
        train,test=next(iter(xval([r for r in tbl.rows if y(r)!="?"],5)))
        rows=perClass(train[:4000],1000); ys=[y(r) for r in rows]
        w,_=rweigh(idx,rows,ys,bs); w=groups.prune(w,.1)
        per=[len({bs[b][0] for b in idx[id(r)] if b in w}) for r in test[:200]]
        if per: v.append((mean(per), len(tbl.cols.x), key(f)))
      except Exception: pass
  return v

def cls():
  v=[]
  cls = [l.strip() for l in                       # notbad Table 3's 98:
         open(os.path.expanduser(                   # 61 SE + 37 controls
           "~/gh/enuf-dev/etc/exp/cls_sets.txt")) if l.strip()]
  for f in sorted(cls, key=os.path.getsize):
    try:
      tbl=Tbl(csv(f)); at=tbl.cols.klass
      if at is None: continue
      y=lambda r: r[at]
      bs,at_=groups.index(tbl,5); idx={id(r):at_(r) for r in tbl.rows}
      train,test=next(iter(xval(tbl.rows,5)))
      rows=perClass([r for r in train[:4000] if y(r)!="?"],200,y)
      ks=[y(r) for r in rows]
      if len(set(ks))<2: continue
      w,matched=cweigh(idx,rows,ks,bs); w=groups.prune(w,.1)
      per=[]
      for r in test[:200]:
        ats=set()
        for c,rule in w.items():
          for x in matched(r,c):
            if x in rule:
              ats |= ({bs[x][0]} if isinstance(x,int)
                      else {bs[x[0]][0], bs[x[1]][0]})
        per.append(len(ats))
      if per: v.append((mean(per), len(tbl.cols.x), key(f)))
    except Exception: pass
  return v

out={"optimize":opt(),"regression":reg(),"classification":cls()}
json.dump(out, open(os.path.expanduser(
  "~/gh/enuf-dev/etc/exp/out4k/attrs.json"),"w"))
for k,v in out.items():
  pct=sorted(100*a/max(1,b) for a,b,_ in v)
  n=sorted(a for a,_,_ in v); cols=sorted(b for _,b,_ in v)
  q=lambda s,p: s[int(p*(len(s)-1))]
  print(f"{k:16} {len(v):4} sets | attrs touched med {q(n,.5):5.1f} | "
        f"x cols med {q(cols,.5):5.0f} | PERCENT q25 {q(pct,.25):5.1f} "
        f"med {q(pct,.5):5.1f} q75 {q(pct,.75):5.1f} max {pct[-1]:5.1f} "
        f"mean {st.mean(pct):5.1f}")
