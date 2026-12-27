# enuf rules: the algorithm

Cut every column into bins. Weigh each bin against the goal. Throw
away the weak weights. Add up what is left. That is the whole
learner, and it does classification and regression with one body of
code: `xplain.py` holds the parts that do not care what the goal is,
and `classify.py` and `regress.py` each say what their goal wants.

Below, `classify=True` stands in for that split. In the code there is
no such flag -- `classify.rules()` and `regress.rules()` are the two
settings -- but one function reads better than two, and it puts the
asymmetry where you can see it.

## One algorithm, found twice

The method was worked out on the optimizer, where the job is concrete:
label 45 rows, find the x ranges where good rows live, say what to
change.  Four steps did it -- **bin** the columns, **weigh** each bin
against the goal, **prune** the weak ones, **vote** by adding up what
a row matches.

Classification and regression turned out to be the same four steps
with one addition.  A quantity has no classes to reason within, so its
rows must first be cut into **groups**; a discrete y arrives already
grouped, by its own classes.  That is the whole difference:

```python
def rules(table, rows, y, classify=False, group=False):
  "bin, group, weigh, prune, vote."
  bins = discretize(table)              # 1. bin:   5 or 10 per column
  for g in (regions(rows, y) if group else [rows]):     # 2. group
    w = weigh(g, bins, y, classify)                     # 3. weigh
    w = {c: v for c, v in w.items()                     # 4. prune
         if abs(v) >= 0.1 * max(abs(w.values()))}
  return lambda row: vote(w[region(row)], matched(row, bins), classify)
```

| | optimize | classify | regress |
|---|---|---|---|
| **bin** | 5 per column | 5 | 10 if big, else 5 |
| **group** | none: 45 labels is one group | none: the classes ARE the groups | grown, while a cut pays |
| **weigh** | a bin's summed (d2h − mean) | per class, its best bin per attribute, plus bin pairs | points for every bin, backfit |
| **prune** | eps = 0.1, at most 12 | eps = 0.1 | eps = 0.1 |
| **vote** | add the matched points, then WRITE them into the row | argmax of per-class z-scored tallies | add the matched points to the group's median |

Only `group` and the two task-specific halves of `weigh`/`vote` differ,
and every one of those differences is a measurement (below), not a
preference.  The code says it the same way: `groups.py` holds bin,
group and prune, knowing nothing of classes or quantities, while
`classify.py` and `regress.py` each supply their `weigh` and `vote`.
`optimize.py` needs none of it -- it imports only `data` and `lib`.

## The verbs, one at a time

## bin

```python
def discretize(table, n):
  "Numbers: n equal-frequency bins. Symbols: one bin each."
  for col in table.x:
    yield from (col.values if col.isSymbolic else
                equalFrequency(col.values, n))
```

## group

The verb the optimizer never needed.  Its 45 labels are one group, and
a discrete goal arrives already grouped by its classes -- cutting those
further only fragments them (-0.9, -6.1, -0.24 AUC, measured three
ways).  Only a quantity asks for regions, and they pay: +9.3.

```python
def group(rows, y):
  "Split while a split pays; keep the tree only if a holdout agrees."
  tree = grow(rows, y)
  return leaves(tree) if better(tree, flat(rows), holdout) else [rows]

def grow(rows, y, depth=6, leaf=15):
  b = bin whose in/out split most reduces the variance of y
  if depth == 0 or len(rows) < 2*leaf or gain(b) < (1/16) * variance(y):
    return Leaf(rows)
  return Node(b, grow(rows in b), grow(rows not in b))
```

## weigh

```python
def weigh(rows, bins, y, classify):
  if classify:                 # a class PEAKS somewhere
    for k in classes(y):
      for a in attributes:
        w[k][bestBin(a, k)] = surprise(k, bin)
      for (b1, b2) in pairs(strongest8Attributes(k)):
        w[k][(b1, b2)] = surprise(k, cell) * n/(n + 4)
  else:                        # a quantity is read off a CURVE
    mu = median(y)
    repeat 3 times:            # backfit
      for a in attributes:
        for b in bins(a):      # EVERY bin, not just the best
          w[b] = median(y - predicted, for rows in b) * n/(n + 2)
  return w
```

`surprise(k, c)` is how far class `k` is from its expected share of
container `c`: `share(k) * |c| - count(k in c)`, over `|k|`. The
`n/(n+k)` terms damp the verdict of small samples.

## prune

```python
def prune(w, eps=0.1):
  "Drop what is noise by this rule's own scale."
  return {c: v for c, v in w.items() if abs(v) >= eps * max(abs(w.values()))}
```

## vote

```python
def vote(w, mine, classify):       # mine = the containers this row is in
  if classify:                     # every container votes for its class
    return argmax(zscore_k(sum(w[k][c] for c in mine)) for k in classes)
  return mu + sum(w[c] for c in mine)    # no election: the sum IS the answer
```

The numeric sum interpolates: a bin's points slide toward its
neighbour's when the row sits near the bin's edge, so the model
predicts along the curve rather than in steps.

## What the two goals chose, and why

Every row below is a measurement, not a preference. See
[rules.pdf](rules.pdf) (classification, 111 data sets) and
[regrules.pdf](regrules.pdf) (regression, 94 data sets).

| | classify | regress |
|---|---|---|
| groups | none: the classes already partition the goal, and x-regions only fragment them (−0.9, −6.1, −0.24 AUC, three ways) | grown while splits pay (+9.3, winning on 46 of 94) |
| bins per attribute | one, the class's best: a class **peaks** | all of them: a quantity is a **curve** |
| pairs of bins | yes, over its top 8 (+2.4 AUC, 86 of 120 sets) | no: −18.9, losing on 76 of 94 sets |
| prune | eps = 0.1 | eps = 0.1 (same knee, found separately) |
| vote | argmax of per-class z-scored tallies | group median plus the matched points |

The asymmetry has one sentence behind it. A classification model
already holds as many theories as the data has classes, so what it
lacked was **conjunction** -- and pairs of bins supply that. A
regression model holds exactly one theory for the whole table, so
what it lacked was **multiplicity** -- and groups supply that. Give
either task the other's cure and it loses points.

## Size of a model

A prediction is explained by the containers it matched: at most 8
conditions for regression (one per attribute, plus the group's path),
and the attributes plus up to 15 cells for classification. Models run
10 to 15 weighted conditions per rule after pruning. Pruning at
eps=0.1 halves a rule for about one point of score.

## Size of the code

Incremental code lines -- no blanks, docstrings, comments or tests.
Each cell counts only what it adds beyond the columns to its left, so
reading left to right is the order you would build them in.

| verb | lib+data | forest | plan | classify | regress |
|---|---|---|---|---|---|
| bin | – | 9 | 12 | 11 | – |
| group | – | 27 | – | – | 34 |
| weigh | – | 17 | 8 | 20 | 33 |
| prune | – | – | – | 8 | – |
| vote | – | 1 | 1 | 12 | 1 |
| skeleton | 123 | – | 15 | 10 | 2 |
| **new** | **123** | **54** | **36** | **61** | **70** |
| running | 123 | 177 | 213 | 274 | **344** |

What the shape says:

* **The foundation is a third of everything.** lib+data is csv, cli,
  settings, cross-validation, Num/Sym/Tbl, Welford, distance, d2h,
  win. Every learner after it is cheap because it exists.
* **The forest spends 27 of its 54 lines on `group`** -- thirty
  overlapping partitions in distance space -- and spends nothing on
  `prune`. Grouping is cheap to write and expensive to read: no
  reader can say which group a row joined, or why.
* **`weigh` is where the goals actually differ**: 8, 20, 33 for plan,
  classify, regress. That tracks what each goal needs -- one score
  per bin, versus per-class bins plus conjunctions, versus a whole
  dose-response curve with interpolation.
* **Only classify pays for `prune`; regress reuses it free.** That is
  the code-level echo of one eps serving both.
* **plan is the bargain at 36**, and 15 of those are its evaluation
  harness. The learner proper is 21 lines.

### What this table is not

It counts the five verbs, not the repository. Running `wc` over every
shipped line -- same exclusions, but counting module-level imports and
settings, the statistics, and every helper -- gives **522**:

| | lines |
|---|---|
| the five verbs, above | 344 |
| module level (imports, settings docstrings, constants) | 90 |
| stats.py (cliffs, ks, same, rank, auc) | 35 |
| the forest's numeric twin (`regress`, `weight`) | 16 |
| plan's `show` and `main` | 10 |
| shared or double-counted across cells | 27 |

Two of those deserve naming. **stats.py is load-bearing**: every
"rank 1 / rank 2" in the result tables comes from Cliff's delta and
Kolmogorov-Smirnov. And the forest's regression twin is not free
reuse -- its leaves answer with a nearest row's y, and its columns are
weighted by correlation ratio, which is 16 lines the classification
forest does not have.

So: **344 lines of rule learning, 522 lines shipped, no dependencies.**

## Scores

One protocol for every treatment: 5x2 cross-validation (10 folds), at
most 4000 training rows handed over, the same 1000 test rows.

| treatment | classification (AUC, 111 sets) | regression (score, 94 sets) |
|---|---|---|
| TabICL | 89 ± 15 | 62 ± 31 |
| LightGBM | 85 ± 18 | 51 ± 36 |
| enuf forest | 84 ± 16 | 52 ± 30 |
| **enuf rules** | **82 ± 15** | **52 ± 30** |

Both rule learners sit one rank below TabICL and level with a random
forest; the regression rules edge LightGBM.
