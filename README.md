**Retired: see [github.com/timm/enuf](https://github.com/timm/enuf).**

# enuf-dev, branch 26dec23

Workshop for [enuf](https://github.com/timm/enuf): six small Python
files, no dependencies, that plan, classify and regress over tabular
data.

    lib.py       tricks that know nothing about tables or settings
    stats.py     cliffs, ks, same, rank, auc
    data.py      Num, Sym, tables, bins, distance to the ideal
    plan.py      label a few rows, find the x ranges where good rows live
    classify.py  30 small trees over binned rows; scored by AUC
    regress.py   the same trees with weighted columns; scored by MAE

    make check   run every file's own tests
    make enuf    generate the package, and its listing, into ../enuf
    make sh      work shell: vi = nvim --clean, repo aliases

Each file runs alone: `python3 -B plan.py -h`.

Everything else (the rdr/rde ladder, the tree, Lisp and Lua lines, the
paper's rigs and `runs/`) stays on `master`.

(c) 2026 Tim Menzies <timm@ieee.org>, MIT license.
