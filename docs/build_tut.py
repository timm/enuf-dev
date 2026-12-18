#!/usr/bin/env python3
"Build docs/enuf-tut.html from enuf.py's AST. Self-contained, no deps."
import json, re, sys, html

J = json.load(open(sys.argv[1]))
D = J["defs"]
OUT = sys.argv[2]
# worked solutions live in answers.py; the page shows its real source,
# collapsed, so it cannot drift from what the student actually runs
A = json.load(open(sys.argv[5]))["defs"] if len(sys.argv) > 5 else {}

# ---- budgets, checked at the end -----------------------------------
MAX_LESSON_WORDS, MIN_LESSON_WORDS = 120, 70
MAX_PARA_WORDS, MAX_EXCERPT_LINES, MAX_TOTAL_CODE = 45, 8, 90
MAX_CODE_COLS = 76   # so no example box ever scrolls sideways

def sig(n): return D[n]["sig"]
def line(n): return D[n]["line"]

def excerpts(*names):
  "Several defs' real source, in file order, as one excerpt."
  out = "\n".join(D[n]["src"] for n in sorted(names, key=lambda n: D[n]["line"]))
  assert len(out.split("\n")) <= MAX_EXCERPT_LINES, f"{names}: too long"
  return out

def excerpt(name, keep=None):
  "First `keep` lines of a def's real source, from the AST."
  s = D[name]["src"].split("\n")
  s = s[:keep] if keep else s
  assert len(s) <= MAX_EXCERPT_LINES, f"{name}: {len(s)} lines"
  return "\n".join(s)

# ---- the seven lessons ---------------------------------------------
# Each: title, badge, prose (<=120 words), code excerpt, pills, exercise
LESSONS = [
 dict(id="L1", ans="goals", badge="DATA · Layer 0", title="The header is the schema",
   nodes=["Tbl"], src=excerpt("Tbl", 8),
   prose="""Nothing configures <code>enuf</code>. The csv header does it.
   <code>Tbl</code> reads each name and decides everything from its
   spelling: an uppercase first letter means a number, so the column gets
   a <code>Num</code>; anything else gets a <code>Sym</code>. A trailing
   <code>+</code> or <code>-</code> marks a goal to maximize or minimize,
   <code>!</code> marks the class, <code>X</code> says ignore me. Those
   four characters replace a schema file, a config parser, and a class
   hierarchy.""",
   ex=dict(cmd="python3 -B my.py --rows",
     want="398 rows, 4 x columns, 3 goals",
     task="""Copy <code>auto93.csv</code> to <code>mine.csv</code> and rename
     <code>Mpg+</code> to <code>Mpg-</code>. Run
     <code>python3 -B my.py --file mine.csv --rows</code>. The counts do
     not move — but now you are asking for the <em>worst</em> mileage.
     Run <code>--mine</code> and watch the plan rules invert.""",
     trap="""If you rename it to <code>mpg-</code> the count of x columns
     changes too: lowercase made it a <code>Sym</code>, so the goal is now
     scored over symbols, not numbers.""")),

 dict(id="L2", ans="welford", badge="STATS · Layer 0", title="Summaries that never store rows",
   nodes=["Num","Sym","welford","entropy"],
   src=excerpts("Sym", "Num", "welford"),
   prose="""Columns summarize the data that streamed past them; the rows
   themselves are never held twice.
   A <code>Num</code> is the plain tuple <code>(n, mu, m2)</code> and
   <code>welford</code> rolls the next value into it in one pass, so mean
   and variance cost no memory and no second look. A <code>Sym</code> is
   just a <code>dict</code> of counts, and <code>entropy</code> reads its
   diversity. Two primitives, no classes, and the rest of the file is
   built on them.""",
   ex=dict(cmd="python3 -B my.py --tbl",
     want="mid() prints one summary per column; the assertions pass",
     task="""In <code>my.py</code>, write
     <code>print(div(adds([1,2,3,4,5])))</code>. You should get
     <code>1.58</code>. Now feed it <code>[1,2,3,4,500]</code> and watch the
     spread explode — that is why <code>norm</code> later clamps at three
     standard deviations.""",
     trap="""<code>adds([])</code> raises: <code>mean</code> divides by
     <code>len(xs)</code>. Empty columns are a caller's problem, not
     <code>Num</code>'s.""")),

 dict(id="L3", ans="leak", badge="TABLES · Layer 3", title="Clone is how you avoid leaking",
   nodes=["clone","trainTest"], src=excerpt("clone"),
   prose="""<code>clone</code> is one line and it carries the whole
   experimental method. It builds a fresh table from the same header and
   <em>some</em> of the rows, so every summary is recomputed from only
   those rows. When the planner calls <code>clone(tbl, lab)</code> it is
   saying: normalize using the 45 rows I paid to label, not the 398 I can
   see. Skip that, and your means and bin edges quietly carry knowledge
   of the hold-out.""",
   ex=dict(cmd="python3 -B answers.py --leak",
     want="""two rule lists, then <code>rules in common : 2 of 4</code>""",
     task="""Read the two lists. Both were scored from the same 45
     labels; only the <em>summaries</em> differ. Name the two rules that
     survive and say why those two were robust. Harder, and there is no
     flag for it: rebuild that comparison yourself in
     <code>my.py</code>.""",
     trap="""It will not crash, and the win gain often goes <em>up</em>.
     That is exactly what makes leakage dangerous: the cheat looks like
     an improvement.""")),

 dict(id="L4", ans="mink", badge="GEOMETRY · Layer 3", title="Many goals, one number",
   nodes=["disty","norm","minkowski"], src=excerpt("disty"),
   prose="""Goals disagree: light cars accelerate well but carry less.
   <code>disty</code> refuses to weight them by hand. It normalizes each
   goal to 0..1, measures how far the row sits from the ideal corner
   (1 for every <code>+</code>, 0 for every <code>-</code>), and folds
   that into one Minkowski distance. Smaller is better. Everything
   downstream — ranking, acquiring, planning — sorts on this single
   number, which is why none of it needs a solver.""",
   ex=dict(cmd="python3 -B my.py --dist",
     want="distx(r,r) is 0; all distances fall in 0..1",
     task="""Set <code>the.p</code> to 1 (Manhattan) and rerun, then 4.
     At <code>p=1</code> a row trades its goals freely; at
     <code>p=4</code> one bad goal dominates. Which ranking would you
     defend to a manager?""",
     trap="""<code>p</code> is read inside <code>minkowski</code> at call
     time, so setting <code>--p 1</code> changes distances already used
     to pick the labels. Change it before you acquire, not after.""")),

 dict(id="L5", ans="bins", badge="BINS · Layer 1", title="Round the world into bins",
   nodes=["borders","bin"], src=excerpt("borders"),
   prose="""<code>borders</code> samples the sorted values at quantile
   positions, then <code>dict.fromkeys</code> drops repeats, so a column
   of few distinct values keeps few bins. <code>bin</code> maps a value to
   the largest border at or below it. This is the whole of
   <code>enuf</code>'s discretization: no entropy search, no tree
   induction. Ranges become comparable, and a plan can say
   <em>Volume = 70</em> meaning the bin that starts at 70. The planner
   cuts five; the trees cut sixteen, because they are comparing rows
   rather than explaining them.""",
   ex=dict(cmd="python3 -B my.py --bins 2 --mine",
     want="fewer, blunter rules than the default 5 bins",
     task="""Walk <code>--bins</code> through 2, 5, 10, 20. Few bins give
     advice too coarse to act on; many give rules backed by one or two
     rows. Find the point where the top rule stops changing.""",
     trap="""Past about 16 bins most columns stop changing at all: with 45
     labels there are not enough distinct values left to cut.""")),

 dict(id="L6", ans="voters", badge="ENSEMBLE · Layer 2", title="Thirty cheap trees beat one good one",
   nodes=["indexTree","ensemble"], src=excerpt("indexTree", 5),
   prose="""<code>indexTree</code> picks a random row as a pole, sorts the
   rest by distance to it, and splits at the median — no entropy, no
   information gain, no tuning. One such tree is weak.
   <code>ensemble</code> builds thirty, each on half the rows and the square root of the
   columns, then lets their leaves vote. Randomness plus voting buys
   accuracy that a single carefully-grown tree would need far more code
   to reach.""",
   ex=dict(cmd="python3 -B my.py --file ~/gits/moot/classify/soybean.csv"
             " --voters 3 --acc",
     want="""<code>voters=  3  nn=0.547  1nn=0.878   soybean.csv</code>""",
     task="""Walk <code>--voters</code> 1, 10, 30: nn climbs 0.41, 0.72,
     0.79 and still never catches 1nn's 0.878. Now swap the file for
     <code>iris.csv</code>, where nn passes 1nn by 30 voters (0.956 vs
     0.942). Soybean has 19 classes in 300 rows. Why does that hurt a
     voting ensemble more than it hurts one neighbour?""",
     trap="""<code>TypeError: list indices must be integers</code> means
     <code>klass</code> is None: either the table has no <code>!</code>
     column, or <code>--acc</code> came before <code>--file</code>.
     Flags run left to right, so set before you run.""")),

 dict(id="L7", ans="budget", badge="PLAN · Layer 4", title="Contrast, then act",
   nodes=["gains","planner"], src=excerpt("gains", 8),
   prose="""Sort the labels by <code>disty</code>, call the best
   <code>sqrt(n)</code> of them <em>best</em> and the remainder
   <em>rest</em>. Each row votes for the bins it holds, by how far it
   beats the other group's mean, divided by its own group's size so the
   many <em>rest</em> rows cannot out-shout the few <em>best</em> ones.
   Positive bins survive. The ranked list that falls out is both the
   explanation and the plan. No model is trained and no search is run:
   the advice is just an arithmetic contrast between two groups of rows
   you already paid to look at.""",
   ex=dict(cmd="python3 -B my.py --budget 10 --mine",
     want="rules still sensible, but scores much smaller",
     task="""Compare <code>--budget</code> 10, 20, 45, 100. Ten labels
     already name a rule — but not the same one 45 finds. Decide for
     yourself where the advice stops moving.""",
     trap="""Delete the <code>/ len(us)</code> in <code>vote</code> and
     almost every bin goes negative: the 39 rest rows out-vote the 6 best
     ones, and you keep 3 rules instead of 12.""")),
]

IDIOMS = [
 ("<code>o = SimpleNamespace</code>", "the, Tbl, cols",
  "Dotted access without writing a class. <code>o(rows=[], cols=...)</code> is a record, made on the spot."),
 ("<code>match</code> / <code>case</code>", "add, mid, div",
  "Structural polymorphism: one function serves Num, Sym and Tbl by matching their <em>shape</em>, not their type name."),
 ("<code>A if cond else B</code>", "bin, borders, norm",
  "Ternary. <code>bin</code> returns <code>x</code> unchanged when there are no borders, else the border below it."),
 ("<code>sorted(xs, key=fn)</code>", "planner, acquire, someCols",
  "Higher-order hook (OCP): change the ranking by passing a different function, not by editing the sort."),
 ("<code>lambda</code> closures", "win, yOfNearestX, regress",
  "A function that remembers a table. <code>win(tbl)</code> returns a scorer with <code>tbl</code> already baked in."),
 ("<code>:=</code> walrus", "csv",
  "Assign and test at once: <code>if line := line.strip()</code> skips blanks without a second variable."),
 ("<code>*k</code> unpacking", "gains",
  "<code>(s, *k)</code> splices a dict key into a tuple, so <code>(at, v), s</code> never has to be taken apart."),
 ("<code>globals()</code> dispatch", "cli",
  "The CLI is the test list. <code>-x</code> looks up <code>test_x</code>, so adding a test adds a flag."),
]

FURTHER = [
 ("Guru Lessons", [
  ("DSL", "Domain-Specific Language", "Four characters in a header replace a config format.", ["Tbl"]),
  ("SSOT", "Single Source of Truth", "<code>the</code> holds every setting; the CLI writes to it and nothing else.", ["cli"]),
  ("OCP", "Open-Closed Principle", "<code>key=</code> and <code>score=</code> extend behaviour without edits.", ["acquire","someCols"]),
  ("TDD", "Test-Driven Documentation", "Every <code>test_x</code> is a worked example and a regression test.", ["test_all"]),
  ("CLI", "Command-Line Interface", "Twelve lines turn a module into a tool.", ["cli"]),
 ]),
 ("Theory Notes", [
  ("z", "Standard Score", "<code>norm</code> squashes z through a logistic, clamped at three sd.", ["norm"]),
  ("H", "Shannon Entropy", "Diversity of a symbol column, in bits.", ["entropy"]),
  ("Lp", "Minkowski Distance", "One formula spanning Manhattan, Euclidean and beyond.", ["minkowski"]),
  ("D2h", "Distance to Heaven", "Many goals collapsed to one comparable number.", ["disty"]),
  ("[1]", "Welford's Online Variance", "Mean and variance in one pass, numerically stable.", ["welford"]),
 ]),
 ("AI Notes", [
  ("k-NN", "Nearest Neighbours", "Row-to-row distance gives inference you can point at.", ["distx","yOfNearestX"]),
  ("xval", "Cross-Validation", "5x2 splits keep training away from the hold-out.", ["trainTest"]),
  ("[2]", "Active Learning", "Label the row that best separates good from bad, not a random one.", ["acquire","moreBestThanRest"]),
  ("[3]", "Contrast Set Mining", "Rules come from what best rows do that rest rows do not.", ["gains"]),
  ("[4]", "Random Projection Forests", "Random poles, median splits, thirty votes.", ["indexTree","ensemble"]),
 ]),
]

# ---- html ----------------------------------------------------------
def solution(name):
  "The worked answer, collapsed, sliced straight out of answers.py."
  k = f"test_{name}"
  if k not in A: return ""
  return (f'<details class="sol"><summary>Worked solution</summary>'
          f'<pre><code>python3 -B answers.py --{name}</code></pre>'
          f'<pre><code>{html.escape(A[k]["src"])}</code></pre></details>')

def pills(ns):
  return " ".join(f'<button class="pill" data-go="{n}">{n}</button>' for n in ns)

def esc(s): return html.escape(s)

lesson_html = []
for i, L in enumerate(LESSONS, 1):
  words = len(re.sub(r"<[^>]+>", " ", L["prose"]).split())
  assert MIN_LESSON_WORDS <= words <= MAX_LESSON_WORDS, f"{L['id']}: {words} words"
  e = L["ex"]
  lesson_html.append(f"""
<article class="lesson" id="{L['id']}">
  <header><h3>{i}. {L['title']}</h3><span class="badge">{L['badge']}</span></header>
  <p>{L['prose']}</p>
  <pre><code>{esc(L['src'])}</code></pre>
  <p class="pillrow">Open in the graph: {pills(L['nodes'])}</p>
  <div class="try">
    <h4>Try it &middot; 5 minutes</h4>
    {f'<p class="hard"><b>Warning: not easy.</b> {e["hard"]}</p>' if e.get("hard") else ""}
    <pre><code>{esc(e['cmd'])}</code></pre>
    <p><b>You should see:</b> {e['want']}</p>
    <p><b>Now change it:</b> {e['task']}</p>
    <p class="trap"><b>If it looks wrong:</b> {e['trap']}</p>
    {solution(L['ans'])}
  </div>
</article>""")

idiom_rows = "".join(
  f"<tr><td>{a}</td><td class='where'>{b}</td><td>{c}</td></tr>"
  for a, b, c in IDIOMS)

far_cols = ""
for title, items in FURTHER:
  rows = "".join(
    f"<li><span class='acr'>{a}</span><b>{b}</b><br>{c}"
    f"<br><span class='pillrow'>{pills(ns)}</span></li>" for a, b, c, ns in items)
  far_cols += f"<div class='farcol'><h4>{title}</h4><ul>{rows}</ul></div>"

PROMPT = open(sys.argv[3]).read() if len(sys.argv) > 3 else ""

doc = open(sys.argv[4]).read() if len(sys.argv) > 4 else ""
page = doc.replace("@@LESSONS@@", "".join(lesson_html)) \
          .replace("@@IDIOMS@@", idiom_rows) \
          .replace("@@FURTHER@@", far_cols) \
          .replace("@@DATA@@", json.dumps(D, separators=(",", ":"))) \
          .replace("@@NLINES@@", str(J["nlines"])) \
          .replace("@@NDEFS@@", str(J["ndefs"])) \
          .replace("@@NEDGES@@", str(J["nedges"])) \
          .replace("@@NLAYERS@@", str(J["nlayers"])) \
          .replace("@@PROMPT@@", esc(PROMPT))
open(OUT, "w").write(page)

# ---- verify the budgets --------------------------------------------
# measure only what a reader sees: no <script>, no footer prompt dump
vis = re.sub(r"<script.*?</script>", "", page, flags=re.S)
vis = re.sub(r"<details.*?</details>", "", vis, flags=re.S)
pres = re.findall(r"<pre[^>]*>(.*?)</pre>", vis, re.S)
codelines = sum(len(re.sub(r"<[^>]+>", "", p).strip().split("\n")) for p in pres)
# lesson bodies have their own 70-120 budget; everything else gets 45
rest = re.sub(r"<article.*?</article>", "", vis, flags=re.S)
rest = re.sub(r"<pre.*?</pre>", "", rest, flags=re.S)
paras = [len(re.sub(r"<[^>]+>", " ", p).split())
         for p in re.findall(r"<p[^>]*>(.*?)</p>", rest, re.S)]
lesson_paras = [len(re.sub(r"<[^>]+>", " ", p).split())
         for p in re.findall(r"<p[^>]*>(.*?)</p>", vis, re.S)]
longest = max(paras)
print(f"wrote {OUT}: {len(page)/1024:.0f}KB")
print(f"  code lines on page : {codelines}  (budget {MAX_TOTAL_CODE})")
print(f"  prose paragraphs   : {len(paras)}, median "
      f"{sorted(paras)[len(paras)//2]}, longest {longest} (budget {MAX_PARA_WORDS})")
print(f"  all paragraphs     : {len(lesson_paras)}, median "
      f"{sorted(lesson_paras)[len(lesson_paras)//2]}")
print(f"  lessons            : {len(LESSONS)}, each "
      f"{MIN_LESSON_WORDS}-{MAX_LESSON_WORDS} words  OK")
assert codelines <= MAX_TOTAL_CODE, f"too much code: {codelines}"
assert longest <= MAX_PARA_WORDS, f"paragraph too long: {longest}"
# every "Try it" box must carry its own answer flag
tries = re.findall(r'<div class="try">(.*?)</div>', page, re.S)
assert len(tries) == len(LESSONS), f"{len(tries)} try-boxes, {len(LESSONS)} lessons"
for L, box in zip(LESSONS, tries):
  assert f"--{L['ans']}" in box, f"{L['id']}: answer --{L['ans']} not in its Try it box"
print(f"  answer keys        : {len(tries)}/{len(LESSONS)} inside their Try it boxes")

cols = [(len(l), l) for p in pres
        for l in html.unescape(re.sub("<[^>]+>", "", p)).strip().split("\n")]
widest = max(cols)
print(f"  widest code line   : {widest[0]} cols (budget {MAX_CODE_COLS})")
assert widest[0] <= MAX_CODE_COLS, f"line too wide ({widest[0]}): {widest[1]}"
print("  budgets            : all pass")
