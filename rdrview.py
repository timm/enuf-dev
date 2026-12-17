#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# rdrview : draw one rdr tree as a web page (nested, click to fold)
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
# usage: python3 -B rdrview.py file.csv [out.html]
# Grows on half the rows (max 500); bars count the held-out rows.
import sys, random, tempfile, pathlib
from html import escape
from rdr import rdr, walk, TRAIN
from enuf import the, data, clone, shuffle, binned, borders

CSS = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--dim:#52514e;--line:#d9d8d4;
 --ok:#2a78d6;--bad:#eb6834}
@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--ink:#fff;
 --dim:#c3c2b7;--line:#444340;--ok:#3987e5;--bad:#d95926}}
body{background:var(--bg);color:var(--ink);margin:24px;
 font:14px/1.5 system-ui,sans-serif}
h1{font-size:20px;margin:0}p{color:var(--dim);margin:4px 0 12px}
.kids{margin-left:10px;padding-left:18px;border-left:1px solid var(--line)}
summary,.rule{padding:3px 4px 3px 18px;cursor:default}
summary{cursor:pointer;list-style:none;position:relative}
summary::-webkit-details-marker{display:none}
summary::before{content:"\\25B8";position:absolute;left:3px;
 color:var(--dim)}
details[open]>summary::before{content:"\\25BE"}
summary:hover,.rule:hover{background:color-mix(in srgb,var(--ink) 6%,
 transparent)}
.w{color:var(--dim)}b{font-weight:600}.n{color:var(--dim);
 font-variant-numeric:tabular-nums;font-size:12px}
.bar{display:inline-flex;gap:2px;margin:0 6px 0 12px;vertical-align:middle}
.bar i{height:8px;border-radius:2px;display:block}
.ok{background:var(--ok)}.bad{background:var(--bad)}
.key i{display:inline-block;width:10px;height:10px;border-radius:2px;
 margin:0 5px 0 12px}button{font:inherit;margin-right:6px}
"""

def words(tbl, test):                    # bins back to real values
  at, op, b = test; c, name = tbl.cols.all[at], tbl.cols.names[at]
  if type(c) is dict:                    # same order as enuf's `binned`
    vs = sorted(c, key=lambda v: (-c[v], str(v)))[:the.cuts - 1]
    return f"{name} = {vs[b] if b < len(vs) else '(rare value)'}"
  bs = borders(c, [r[at] for r in tbl.rows], the.cuts)
  return (f"{name} ≥ {bs[b]}" if op == ">=" else
          f"{name} < {bs[b+1]}")

def page(tbl, root, test, title):
  hits, go = {}, walk(root)
  for u, k in test:
    n = go(u)[0]; h = hits.setdefault(id(n), [0, 0]); h[n.klass != k] += 1
  top = max(map(sum, hits.values()))
  def line(n, word):
    ok, bad = hits.get(id(n), [0, 0])
    bar = "".join(f'<i class="{c}" style="width:{max(2, 160*x/top):.0f}px">'
                  "</i>" for c, x in (("ok", ok), ("bad", bad)) if x)
    s = " and ".join(words(tbl, t) for t in n.tests) or "true"
    return (f'<span class="w">{word}</span> {escape(s)} '
            f'<span class="w">then</span> <b>{escape(str(n.klass))}</b>'
            f'<span class="bar">{bar}</span>'
            f'<span class="n">{ok} right, {bad} wrong</span>')
  def draw(n, word):                     # else-chains are siblings
    out = []
    while n:
      s = line(n, word)
      if n.kids[True]:
        out += [f"<details open><summary>{s}</summary><div class=kids>",
                draw(n.kids[True], "except if"), "</div></details>"]
      else: out += [f'<div class="rule">{s}</div>']
      n, word = n.kids[False], "else if"
    return "\n".join(out)
  good = sum(h[0] for h in hits.values())
  fold = lambda v: ("document.querySelectorAll('.kids details')"
                    f".forEach(d=>d.open={v})")
  return f"""<!DOCTYPE html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width"><title>{title}</title>
<style>{CSS}</style><h1>{title}</h1>
<p>{100*good/len(test):.0f}% right on {len(test)} held-out rows. Each bar
counts the held-out rows where that rule had the final say.</p>
<p class=key><button onclick="{fold('true')}">Open all</button>
<button onclick="{fold('false')}">Fold all</button>
<i class=ok></i>right<i class=bad></i>wrong</p>
{draw(root, "if")}</html>"""

def main(f, out=None):
  random.seed(the.seed)
  name = pathlib.Path(f).stem; t = data(f); at = t.cols.klass
  rows = shuffle([r for r in t.rows if r[at] != "?"])
  cut = min(TRAIN, len(rows) // 2)
  t = clone(t, rows[:cut]); _, bins = binned(t)
  root, n = rdr(t, [(bins(r), r[at]) for r in rows[:cut]])
  out = out or f"{tempfile.gettempdir()}/rdr-{name}.html"
  html = page(t, root, [(bins(r), r[at]) for r in rows[cut:]],
              escape(f"{name}: {n} rules from {cut} rows"))
  pathlib.Path(out).write_text(html, encoding="utf-8"); print(out)

if __name__ == "__main__": main(*sys.argv[1:])
