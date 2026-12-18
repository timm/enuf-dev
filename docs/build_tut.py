#!/usr/bin/env python3
"Build docs/enuf-tut.html from enuf.py's AST. Self-contained, no deps."
import ast, json, re, sys, html, textwrap

J = json.load(open(sys.argv[1]))
D = J["defs"]
OUT = sys.argv[2]
# worked solutions live in answers.py; the page shows its real source,
# collapsed, so it cannot drift from what the student actually runs
A = json.load(open(sys.argv[5]))["defs"] if len(sys.argv) > 5 else {}

# ---- budgets, checked at the end -----------------------------------
MAX_LESSON_WORDS, MIN_LESSON_WORDS = 120, 70
MAX_PARA_WORDS, MAX_EXCERPT_LINES, MAX_TOTAL_CODE = 45, 14, 90
MAX_CODE_COLS = 76   # so no example box ever scrolls sideways

PY_KW = ("def class return if elif else for while in not and or is None True "
         "False import from global try except with as lambda yield pass "
         "continue break match case")
TOKENS = re.compile("|".join([
  r'(?P<str>"""(?:[^\\]|\\.)*?"""|"(?:\\.|[^"\\])*")',
  r"(?P<com>#.*)",
  r"(?P<fun>(?<=def )\w+)",
  r"(?P<kw>(?<![\w.])(?:%s)(?![\w]))" % "|".join(PY_KW.split()),
  r"(?P<num>(?<![\w.])\d+\.?\d*(?![\w]))"]))

def hl(src):
  """Escape, then colour, in one pass so a keyword inside a string stays
  a string. Same groups the live inspector uses."""
  out, i = "", 0
  for m in TOKENS.finditer(src):
    out += html.escape(src[i:m.start()], quote=False)
    out += (f'<span class="{m.lastgroup}">'
            f'{html.escape(m.group(), quote=False)}</span>')
    i = m.end()
  return out + html.escape(src[i:], quote=False)

def sig(n): return D[n]["sig"]
def line(n): return D[n]["line"]

def excerpts(*names):
  "Several defs' real source, in file order, as one excerpt."
  out = "\n".join(D[n]["src"] for n in sorted(names, key=lambda n: D[n]["line"]))
  assert len(out.split("\n")) <= MAX_EXCERPT_LINES, f"{names}: too long"
  return out

def excerpt(name, keep=None):
  """First `keep` lines of a def's real source. Must still parse: a cut
  that lands mid-block ships a `for ...:` with no body, which teaches
  the reader that the code is broken."""
  s = D[name]["src"].split("\n")
  s = s[:keep] if keep else s
  out = "\n".join(s)
  assert len(s) <= MAX_EXCERPT_LINES, f"{name}: {len(s)} lines"
  try: ast.parse(textwrap.dedent(out))
  except SyntaxError as e:
    raise AssertionError(f"{name} cut to {keep} lines does not parse: {e.msg}")
  return out

# ---- the seven lessons ---------------------------------------------
# Each: title, badge, prose (<=120 words), code excerpt, pills, exercise
LESSONS = [
 dict(id="L1", ans="goals", badge="DATA · Layer 0", title="The header is the schema",
   nodes=["Tbl"], src=excerpt("Tbl"),
   prose="""Nothing configures <code>enuf</code>. The csv header does it.
   <code>Tbl</code> reads each name and decides everything from its
   spelling: an uppercase first letter means a number, so the column gets
   a <code>Num</code>; anything else gets a <code>Sym</code>. A trailing
   <code>+</code> or <code>-</code> marks a goal to maximize or minimize,
   <code>!</code> marks the class, <code>X</code> says ignore me. Those
   four characters replace a schema file, a config parser, and a class
   hierarchy.""",
   ex=dict(run="python3 -B my.py --rows",
     see="398 rows, 4 x columns, 3 goals",
     then="""Point it at another table:<br><code>python3 -B my.py --file
     ~/gits/moot/classify/iris.csv --rows</code>""",
     think="""iris reports <b>0 goals</b>. You configured nothing, so what
     in that file's first line made the difference?""",
     trap="""No output? The path is wrong. The data lives wherever you
     cloned moot.""")),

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
   ex=dict(run="python3 -B my.py --num",
     see="[1, 2, 3, 4, 5]    mid=   3.00  div=   1.58",
     then="""Read the second line, where one value is 500 instead of 5.
     Both were summarized the same way.""",
     think="""<code>div</code> jumps from 1.58 to 222.49. If distances used
     that spread raw, what happens to every other row?""",
     trap="""Looking for the five numbers? They are gone. Only
     <code>(n, mu, m2)</code> was kept.""")),

 dict(id="L3", ans="leak", badge="TABLES · Layer 3", title="Clone is how you avoid leaking",
   nodes=["clone","trainTest"], src=excerpt("clone"),
   prose="""<code>clone</code> is one line and it carries the whole
   experimental method. It builds a fresh table from the same header and
   <em>some</em> of the rows, so every summary is recomputed from only
   those rows. When the planner calls <code>clone(tbl, lab)</code> it is
   saying: normalize using the 45 rows I paid to label, not the 398 I can
   see. Skip that, and your means and bin edges quietly carry knowledge
   of the hold-out.""",
   ex=dict(run="python3 -B answers.py --leak",
     see="rules in common : 2 of 4",
     then="""Read the two lists above that line. Both were scored from the
     same 45 labels; only the <em>summaries</em> came from elsewhere.""",
     think="""Two of the four rules are the same in both lists. Which two?
     Those are the ones that did not depend on the extra rows.""",
     trap="""Nothing looks broken, and scores often look <em>better</em>.
     That is what makes leakage expensive to find.""")),

 dict(id="L4", ans="mink", badge="GEOMETRY · Layer 3", title="Many goals, one number",
   nodes=["disty","norm","minkowski"], src=excerpt("disty"),
   prose="""Goals disagree: light cars accelerate well but carry less.
   <code>disty</code> refuses to weight them by hand. It normalizes each
   goal to 0..1, measures how far the row sits from the ideal corner
   (1 for every <code>+</code>, 0 for every <code>-</code>), and folds
   that into one Minkowski distance. Smaller is better. Everything
   downstream — ranking, acquiring, planning — sorts on this single
   number, which is why none of it needs a solver.""",
   ex=dict(run="python3 -B my.py --dist",
     see="all distances fall between 0 and 1",
     then="""Change the exponent:<br><code>python3 -B my.py --p 1
     --dist</code>, then <code>--p 4</code>.""",
     think="""The best row barely moves, but its score does: 0.061 at
     p=1, 0.075 at p=2, 0.093 at p=4. Bigger p punishes the one worst
     goal harder. Which car would you rather buy?""",
     trap="""<code>--p</code> must come before <code>--dist</code>. Flags
     run left to right, so a flag after the test is set too late.""")),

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
   ex=dict(run="python3 -B my.py --mine",
     see="0.18 Volume = 70",
     then="""Coarsen the bins:<br><code>python3 -B my.py --bins 2
     --mine</code>, then <code>--bins 20</code>.""",
     think="""Two bins say 'smallish engine'. Twenty name a narrow band.
     Which could a manager act on?""",
     trap="""Top rule unchanged between 2 and 5 bins? That is real:
     <code>Volume = 70</code> is the lowest bin either way.""")),

 dict(id="L6", ans="voters", badge="ENSEMBLE · Layer 2", title="Thirty cheap trees beat one good one",
   nodes=["indexTree","ensemble"], src=excerpt("indexTree", 5),
   prose="""<code>indexTree</code> picks a random row as a pole, sorts the
   rest by distance to it, and splits at the median — no entropy, no
   information gain, no tuning. One such tree is weak.
   <code>ensemble</code> builds thirty, each on half the rows and the square root of the
   columns, then lets their leaves vote. Randomness plus voting buys
   accuracy that a single carefully-grown tree would need far more code
   to reach.""",
   ex=dict(run="python3 -B my.py --file ~/gits/moot/classify/iris.csv"
               " --voters 1 --acc",
     see="voters=  1  nn=0.773  1nn=0.942   iris.csv",
     then="""Add voters: <code>--voters 5</code>, then
     <code>--voters 30</code>.""",
     think="""nn goes 0.773, 0.911, 0.956 while 1nn stays at 0.942. One
     tree is worse than one neighbour; thirty are better. Where did the
     extra accuracy come from, given no tree got any smarter?""",
     trap="""<code>TypeError: list indices must be integers</code> means
     <code>--acc</code> ran before <code>--file</code>. Flags are read
     left to right, so put <code>--file</code> first.""")),

 dict(id="L7", ans="budget", badge="PLAN · Layer 4", title="Contrast, then act",
   nodes=["gains","planner"], src=excerpt("gains"),
   prose="""Sort the labels by <code>disty</code>, call the best
   <code>sqrt(n)</code> of them <em>best</em> and the remainder
   <em>rest</em>. Each row votes for the bins it holds, by how far it
   beats the other group's mean, divided by its own group's size so the
   many <em>rest</em> rows cannot out-shout the few <em>best</em> ones.
   Positive bins survive. The ranked list that falls out is both the
   explanation and the plan. No model is trained and no search is run:
   the advice is just an arithmetic contrast between two groups of rows
   you already paid to look at.""",
   ex=dict(run="python3 -B my.py --budget 10 --mine",
     see="0.15 origin = 3",
     then="""Buy more labels: <code>--budget 45</code>, then
     <code>--budget 100</code>.""",
     think="""Ten labels already name a rule, but not the one 45 finds.
     When did the advice stop moving?""",
     trap="""Scores shrink as the budget grows: they are per-row averages,
     so more rows means a smaller share each. Compare order, not size.""")),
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
 ("<code>yield</code> generators", "csv, ensemble",
  "Rows stream: <code>csv</code> never holds the file, <code>leaves</code> never holds 30 leaves."),
 ("<code>def f(rows=[])</code>", "clone",
  "Python's famous mutable-default trap &mdash; safe here only because <code>clone</code> never writes to it."),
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
          f'<pre><code>{hl(A[k]["src"])}</code></pre></details>')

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
  <pre><code>{hl(L['src'])}</code></pre>
  <p class="pillrow">Open in the graph: {pills(L['nodes'])}</p>
  <div class="try">
    <h4>Try it &middot; 5 minutes</h4>
    <p class="st"><b>1 &middot; Run this</b> &mdash; copy the whole line.</p>
    <pre><code>{esc(e['run'])}</code></pre>
    <p class="st"><b>2 &middot; You should see</b><br>
       <code>{esc(e['see'])}</code></p>
    <p class="st"><b>3 &middot; Change one thing</b><br>{e['then']}</p>
    <p class="st"><b>4 &middot; Think</b><br>{e['think']}</p>
    <p class="trap"><b>If it looks wrong</b><br>{e['trap']}</p>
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
# static <pre class="py"> blocks in the template get the same treatment
page = re.sub(r'<pre class="py"><code>(.*?)</code></pre>',
              lambda m: "<pre><code>" + hl(html.unescape(m.group(1)))
                        + "</code></pre>", page, flags=re.S)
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
