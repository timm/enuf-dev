#!/usr/bin/env -S python3 -B
"""all.py: one sheet of charts, and three tables, over all three tasks.

  docs/rules_win.png  optimize, per data set     (plus _auc, _score)
  docs/all.tex        score, by task             multirow on the task
  docs/times.tex      seconds, by task
  docs/attrs.tex      attributes a prediction touches, by task

Usage: ~/.venvs/tabicl/bin/python etc/exp/all.py
"""
import json, os, statistics as st, sys
sys.path.insert(0, os.path.expanduser("~/gh/enuf-dev"))
from stats import rank

T = os.path.dirname(os.path.abspath(__file__)) + "/out4k/"
D = os.path.expanduser("~/gh/enuf-dev/docs/")
jl = lambda f, k: {r["file"]: r[k] for r in
                   (json.loads(l) for l in open(T + f) if l.startswith("{"))
                   if k in r}

# -- the three tasks, each with its four treatments ------------------------
def task(name, yard, score, secs, attrs, note):
  "A task's arms, kept to the data sets where every arm has a number."
  both = sorted(set.intersection(*(set(d) for d in score.values())))
  return dict(name=name, yard=yard, note=note, sets=both,
              V={k: [d[f] for f in both] for k, d in score.items()},
              secs=secs, attrs=attrs)

PLAN = ["rules", "TabICL", "LightGBM", "SA", "NSGA3", "XTREE", "DiCE", "revise"]
OPT = task("optimize", r"\footnotesize win",
  {("enuf rules" if k == "rules" else k): jl("opt.out", k) for k in PLAN},
  {k: jl("opt.out", k + "_secs") for k in PLAN},
  jl("opt.out", "rules_chg"),
  "win gain, 45 labels; 100 = the table's best row")
# cfrl had a 1000-label budget and ran on 12 of these sets, so it cannot
# share their ranking: it goes below the rule, on its own.
EXTRA = ("cfrl@1000", jl("opt.out", "cfrl@1000"), jl("opt.out", "cfrl@1000_secs"))
CLS = task("classification", r"\footnotesize AUC",
  {"enuf rules": jl("cls.out", "rules"),
   "TabICL": jl("tabicl_cls.out", "tabicl"), "LightGBM": jl("lgbm_cls.out", "lgbm")},
  {"rules": jl("times_cls.out", "enuf rules"),
   "TabICL": jl("times_tabicl_cls.out", "tabicl"),
   "LightGBM": jl("times_lgbm_cls.out", "lgbm")}, {},
  "macro AUC")
REG = task("regression",
  r"\footnotesize $1-\mathrm{MAE}/\mathrm{MAE}_0$",
  {"enuf rules": jl("groups.out", "rules"),
   "TabICL": jl("tabicl_reg.out", "tabicl"), "LightGBM": jl("lgbm_reg.out", "lgbm")},
  {"rules": jl("times_reg.out", "enuf rules"),
   "TabICL": jl("times_tabicl_reg.out", "tabicl"),
   "LightGBM": jl("times_lgbm_reg.out", "lgbm")}, {},
  "100(1 - MAE / MAE of guessing the training mean)")
TASKS = [OPT, CLS, REG]

# The chart draws the three treatments every task shares; the table
# carries the rest of optimize's planners, where eight lines would be
# a thicket.
STYLE = {"TabICL": ("#111111", 1.8), "LightGBM": ("#2563a8", 1.6),
         "enuf rules": ("#b03a48", 2.4)}

# -- 1. one sheet, one panel per task --------------------------------------
def sheet():
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.ticker import FixedLocator, NullFormatter
  F = 1.55
  plt.rcParams.update({"font.size": 10 * F, "axes.labelsize": 10 * F,
    "xtick.labelsize": 9 * F, "ytick.labelsize": 9 * F,
    "legend.fontsize": 9 * F, "axes.titlesize": 10 * F})
  panels = ((OPT, "win", -40), (CLS, "AUC", 0), (REG, "score", -40))
  fig, axs = plt.subplots(3, 1, figsize=(13, 7.5))
  for ax, (t, ylab, lo) in zip(axs, panels):
    key = "TabICL"
    order = sorted(range(len(t["sets"])), key=lambda i: t["V"][key][i])
    for k, v in sorted(t["V"].items(), key=lambda kv: -st.mean(kv[1])):
      if k not in STYLE: continue
      c, lw = STYLE[k]
      ax.plot(range(len(order)), [v[i] for i in order], color=c, lw=lw,
              label=f"{k}  {st.mean(v):.0f}$\\pm${st.stdev(v):.0f}")
    ax.set_xlim(-1, len(order)); ax.set_ylim(lo, 103)
    ax.set_xlabel(f"{t['name']}: {len(order)} data sets, sorted by {key};"
                  f"  legend shows mean $\\pm$ sd")
    ax.set_ylabel(ylab)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ticks = list(range(lo, 101, 20))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(FixedLocator(list(range(lo + 10, 100, 20))))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(axis="y", which="both", color="#000", alpha=.22, ls=(0, (4, 3)), lw=.7)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), ncol=1,
              frameon=False, handlelength=1.5, labelspacing=.6,
              borderaxespad=0)
  fig.tight_layout(h_pad=1.8)
  fig.savefig(D + "rules_all.png", dpi=200); fig.savefig(D + "rules_all.pdf")
  plt.close(fig)
  print("wrote rules_all: " + ", ".join(f"{t['name']} {len(t['sets'])}"
                                        for t, _, _ in panels))

# -- the tables ------------------------------------------------------------
HEAD = r"""\documentclass[border=6pt]{standalone}
\usepackage{array,multirow,booktabs,xcolor}
%% rank colours: green is best, red is worst, grey is unranked
\definecolor{r1}{HTML}{1A7F37}\definecolor{r2}{HTML}{2E6FAF}
\definecolor{r3}{HTML}{E3A008}\definecolor{r4}{HTML}{D1495B}
\definecolor{r5}{HTML}{8C2F39}\definecolor{r0}{HTML}{999999}
%% \sbar[rank]{lo}{mid}{hi}: a 40mm strip, coloured by rank.  The bar
%% is mean +- one sd, clipped to the strip, so an end that runs past 0
%% or 100 simply stops there; the dot is the mean.
\newcommand{\sbar}[4][r1]{\makebox[32mm][l]{%%
  \rlap{\color{black!12}\rule[.6ex]{32mm}{.3pt}}%%
  \rlap{\hspace{#2mm}\color{#1}\rule[.52ex]{\dimexpr#4mm-#2mm}{.45ex}}%%
  \rlap{\hspace{\dimexpr#3mm-.85ex}\color{white}\rule[-.1ex]{1.7ex}{1.9ex}}%%
  \rlap{\hspace{\dimexpr#3mm-.6ex}\color{#1}\rule[.1ex]{1.2ex}{1.4ex}}}}
\begin{document}
\setlength{\extrarowheight}{1.5pt}
\begin{tabular}{%s}
\toprule
%s \\
\midrule"""

def bars(lo, hi, W=32):
  "A value -> millimetres, clipped to the strip."
  return lambda v: (min(hi, max(lo, v)) - lo) / (hi - lo) * W

WIDE = (r"\footnotesize task\quad rank\quad treatment\quad mean $\pm$ sd"
        r"\quad\makebox[32mm]{}\quad secs\quad $\times$rules\quad avg. attrs")

def table(path, head, cols, blocks, foot, rule=None):
  """One table, a multirow block per task.  `rule(cells)` returns the
  row's rank, so a rule can be drawn where the rank changes."""
  n = cols.count("l") + cols.count("c") + cols.count("r")
  out = [HEAD % (cols, head)]
  for i, (task, rows) in enumerate(blocks):
    for j, cells in enumerate(rows):
      if rule and j and rule(rows[j - 1]) != rule(cells):
        out += [rf"\cmidrule(l{{2pt}}r{{2pt}}){{2-{n - 1}}}"]
      lead = rf"\multirow{{{len(rows)}}}{{*}}[0pt]{{{task}}}" if j == 0 else ""
      out += [" & ".join([lead] + cells) + r" \\"]
    out += [r"\midrule" if i < len(blocks) - 1 else r"\bottomrule"]
  out += [foot, r"\end{tabular}", r"\end{document}"]
  open(D + path, "w").write("\n".join(out) + "\n")
  print("wrote", path)

def one():
  """Score, seconds and attributes in one sheet: a block per task, and
  inside it a row per treatment, with the task's attribute cost on its
  first row (that cost belongs to enuf rules, the only model here that
  anyone reads)."""
  import math
  A = json.load(open(T + "attrs.json")) if os.path.exists(T + "attrs.json") else {}
  nm = lambda k: "enuf rules" if k == "rules" else k
  x, xt = bars(0, 100), bars(-1, 3)         # score; log10 of a time ratio
  blocks = []
  for t in TASKS:
    R = rank({k: [-v for v in vs] for k, vs in t["V"].items()})
    fs = sorted(set.intersection(*(set(d) for d in t["secs"].values())))
    tot = {nm(k): sum(d[f] for f in fs) for k, d in t["secs"].items()}
    base = tot["enuf rules"]
    rows = []
    for k, v in sorted(t["V"].items(), key=lambda kv: (R[kv[0]], -st.mean(kv[1]))):
      m, d = st.mean(v), st.stdev(v)
      lo, hi = max(0, m - d), min(100, m + d)   # the strip stops at 0 and 100
      r = tot[k] / base
      rows += [[str(R[k]), k, f"{m:.0f} $\\pm$ {d:.0f}",
                rf"\sbar[r{min(5, R[k])}]{{{x(lo):.1f}}}{{{x(m):.1f}}}"
                rf"{{{x(hi):.1f}}}",
                f"{tot[k]:,.0f}", f"{r:.1f}$\\times$"]]
    a = A.get(t["name"])
    if a:
      q = lambda s, p: s[int(p * (len(s) - 1))]
      pct = sorted(100 * c / max(1, b) for c, b in a)
      n = sorted(c for c, _ in a); cols = sorted(b for _, b in a)
      i = next((j for j, c in enumerate(rows) if c[1] == "enuf rules"), 0)
      rows[i] += [f"{q(n,.5):.1f} of {q(cols,.5):.0f} = {q(pct,.5):.0f}\%"]
    for r2 in rows:
      while len(r2) < 7: r2.insert(6, "")
    if t is OPT:                      # cfrl: 1000 labels, 12 sets, no rank
      lbl, g, sec = EXTRA
      fs2 = sorted(set(g) & set(sec))
      if fs2:
        m = st.mean([g[f] for f in fs2]); d = st.stdev([g[f] for f in fs2])
        lo, hi = max(0, m - d), min(100, m + d)
        rows += [["--", lbl + rf" ({len(fs2)} sets)", f"{m:.0f} $\\pm$ {d:.0f}",
                  rf"\sbar[r0]{{{x(lo):.1f}}}{{{x(m):.1f}}}{{{x(hi):.1f}}}",
                  f"{sum(sec[f] for f in fs2):,.0f}",
                  f"{sum(sec[f] for f in fs2) / base:,.0f}$\\times$", ""]]
    blocks += [(rf"\shortstack[l]{{{t['name']}\\\\[2pt]{t['yard']}"
                rf"\\\\[2pt]{len(t['sets'])} sets}}", rows)]
  table("all.tex",
        r"task & rank & treatment & mean $\pm$ sd & "
        r"\makebox[32mm][l]{0\dotfill 50\dotfill 100}"
        r" & secs & $\times$rules & enuf's avg. attrs",
        "llcll rr c", blocks, "",
        None)        # colour already says the rank; no rule needed

if __name__ == "__main__":
  sheet(); one()
