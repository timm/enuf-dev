#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""side.py: every module, one column each, side by side on one page.

The point is the size. A reader should see the whole system at once and
think "that is all of it?" -- which a single flowing listing cannot say,
because files run across column breaks and the eye never finds an end.

Usage: python3 etc/side.py f1.py f2.py ... > docs/code.html
"""
import html, re, sys

KW = ("def class return if elif else for while in not and or is None True "
      "False import from global try except finally with as lambda yield "
      "pass continue break match case raise assert del").split()
TOK = re.compile("|".join([
  r'(?P<str>"""(?:[^\\]|\\.)*?"""|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')',
  r"(?P<com>#.*)",
  r"(?P<fun>(?<=def )\w+)",
  r"(?P<kw>(?<![\w.])(?:%s)(?![\w]))" % "|".join(KW),
  r"(?P<num>(?<![\w.])\d+\.?\d*(?![\w]))"]))

def hl(src):
  "Escape, then colour, in one pass: a keyword inside a string stays one."
  out, i = "", 0
  for m in TOK.finditer(src):
    out += html.escape(src[i:m.start()], quote=False)
    out += (f'<i class={m.lastgroup}>'
            f'{html.escape(m.group(), quote=False)}</i>')
    i = m.end()
  return out + html.escape(src[i:], quote=False)

files = sys.argv[1:]
srcs = {f: open(f).read().rstrip("\n") for f in files}

def splits(src):
  "Line number where the tests begin, or None: everything after is demo."
  for n, l in enumerate(src.split("\n"), 1):
    if re.match(r"# -- Tests? -+", l): return n
  return None

cut = {f: splits(s) for f, s in srcs.items()}
tot = sum(len(s.split("\n")) for s in srcs.values())
test = sum(len(s.split("\n")) - cut[f] + 1 for f, s in srcs.items() if cut[f])

print(f"""<!doctype html><meta charset=utf-8><title>enuf: all of it</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
:root{{color-scheme:light dark;--bg:#fbfaf7;--ink:#1d2321;--soft:#6a737d;
 --line:#dcd9d1;--kw:#0033b3;--str:#a31515;--num:#098658;--fun:#795e26;
 --c0:#0b7d60;--c1:#2563a8;--c2:#7b3fa0;--c3:#8a5a00;--c4:#b03a48;--c5:#3f6b2a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#14181a;--ink:#e2e8e5;
 --soft:#7c8a84;--line:#2b3336;--kw:#96cbfe;--str:#a8ff60;--num:#ff73fd;
 --fun:#f9ee98;--c0:#4fd1a5;--c1:#74aaf0;--c2:#c391e6;--c3:#e0b04a;
 --c4:#f08591;--c5:#9ccf7c}}}}
body{{margin:0;padding:14px 16px 40px;background:var(--bg);color:var(--ink);
 font:14px/1.5 system-ui,-apple-system,sans-serif}}
h1{{font:700 20px/1.2 system-ui;margin:0 0 2px}}
p.sub{{color:var(--soft);margin:0 0 14px;font-size:13px}}
.cols{{display:grid;gap:16px 18px;align-items:start;
 grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}}
.col{{min-width:0;border-top:3px solid var(--c);padding:7px 9px 9px;
 border-radius:3px;background:color-mix(in srgb,var(--c) 5%, transparent)}}
.col h2{{font:700 26px/1 ui-monospace,Menlo,monospace;margin:0 0 7px;
 padding-bottom:6px;border-bottom:1px solid var(--line);color:var(--c);
 letter-spacing:-.02em;display:flex;justify-content:space-between;
 align-items:baseline}}
.col h2 span{{color:var(--soft);font:400 11px ui-monospace,Menlo,monospace}}
pre{{margin:0;font:7.6pt/1.35 ui-monospace,Menlo,monospace;
 white-space:pre;overflow:hidden}}
i{{font-style:normal}}
.kw{{color:var(--kw)}} .str{{color:var(--str)}} .num{{color:var(--num)}}
.fun{{color:var(--fun)}} .com{{color:var(--soft);font-style:italic}}
.n{{color:var(--line)}}
.t{{opacity:.42}}                      /* tests: dimmed, no syntax colour */
.t i{{color:inherit!important;font-style:normal}}
@media(max-width:560px){{pre{{font-size:9pt}}}}
</style>
<h1>enuf &mdash; all of it</h1>
<p class=sub>{len(files)} files, <b>{tot - test} lines of system</b> and
{test} of tests (dimmed), no dependencies. All of it is on this page.</p>
<div class=cols>""")

for f in files:
  lines = srcs[f].split("\n")
  k = cut[f] or 10**9
  body = "".join(
    (f'<span class=t><i class=n>{n:4}</i> {l}</span>\n' if n >= k
     else f"<i class=n>{n:4}</i> {l}\n")
    for n, l in enumerate(hl(srcs[f]).split("\n"), 1))
  i = files.index(f) % 6
  print(f'<div class=col style="--c:var(--c{i})">'
        f'<h2>{html.escape(f)}<span>{len(lines)} lines</span></h2>'
        f'<pre>{body}</pre></div>')

print("</div>")
