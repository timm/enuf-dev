# Rule-learning experiments (branch `rules`, Dec 2026)

Question: can tiny, readable rules over x bins come close to the enuf
forest, LightGBM and TabICL? Experiment-quality code, kept as a record.
Not part of the enuf package.

## Results

- `docs/rules.pdf`    classification, AUC, 104 data sets.
- `docs/regrules.pdf` regression, 57 data sets,
  score = 100 (1 - MAE / MAE of guessing the training mean).
- `docs/rules1.png`, `docs/rules2.png`: charts of the classify result.

Short version. Classify: per class, the best bin of each of the top 8
attributes; median AUC 82 against 87 (enuf forest), 93 (LightGBM), 97
(TabICL). Regression: start at the median, top 4 attributes, one up-bin
and one down-bin each (8 lines); median score 30 against 38 (forest and
LightGBM), 56 (TabICL). `pypy3 -B tiny.py FILE.csv 4` prints such a rule.

## What made what

Raw per-file numbers are in `etc/exp/out/` (the scripts wrote them to
`~/tmp/`, and the table builders read them from there: copy them back,
or edit the paths).

| output            | script                    | notes                      |
|-------------------|---------------------------|----------------------------|
| full.out          | full.py                   | enuf forest; about 1 hour  |
| full2.out         | full2.py                  | rules with all bins        |
| allp*.out         | allp.py, allp8/4/2/1.py   | best bin, top-k attributes |
| reg.out           | reg.py                    | bands, direct, bin tree, forest |
| reg2,3,4.out      | reg2.py, reg3.py, reg4.py | additive points per bin    |
| reg5.out          | reg5.py                   | one or two bins per attribute |
| regsk.out         | regsk.py (CPython, sklearn) | linear, ridge, kNN, CART |
| rcache.json       | etc/exp/rcache.py         | from ~/gh/tab-dev/cache    |
| docs/rules.tex    | etc/exp/tex.py            | ranks by stats.rank        |
| docs/regrules.tex | etc/exp/rtex.py           |                            |
| docs/rules?.png   | etc/exp/pngs.py           | needs matplotlib           |

Shared code, read by the others: abl.py, soft.py, prof2.py, and the
reg.py -> reg2.py -> reg3.py -> reg4.py chain.

## Needs

pypy3 (all but regsk.py and the charts), data at `~/gits/moot`,
cached TabICL / LightGBM scores at `~/gh/tab-dev/cache`.
Run from the repo root. Cache rows were trained on all rows; rules and
the enuf forest were capped (200 rows per class, or 1000 rows).

## Tried, did not help

rules.py (first cut), soft.py (learn from forest votes), clump.py,
exact.py, pure.py (cluster first, then rules), beam.py, beam2.py
(pairs of bins by beam search), bands of y for regression (in reg.py).
Two regression files are skipped: delta.ailerons and delta.elevators
hold text in a number column.
