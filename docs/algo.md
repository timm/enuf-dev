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

## The five verbs

```python
def rules(table, rows, y, classify=False):
  "bin, group, weigh, prune, vote."
  bins   = discretize(table, 5 if classify else 10)
  groups = [rows] if classify else group(rows, y)
  for g in groups:
    w[g] = prune(weigh(g, bins, y, classify), eps=0.1)
  return lambda row: vote(w[groupOf(row)], containers(row, bins), classify)
```

A **container** is a bin, or a pair of bins. A **weight** says how far
a container's rows depart from the baseline. A **prediction** is the
sum of the weights of the containers a row falls in. Nothing else
happens.

## bin

```python
def discretize(table, n):
  "Numbers: n equal-frequency bins. Symbols: one bin each."
  for col in table.x:
    yield from (col.values if col.isSymbolic else
                equalFrequency(col.values, n))
```

## group

Only a numeric goal asks for groups. A discrete goal already arrives
in groups -- its classes -- and cutting those further only fragments
them.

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

## Size

A prediction is explained by the containers it matched: at most 8
conditions for regression (one per attribute, plus the group's path),
and the attributes plus up to 15 cells for classification. Models run
10 to 15 weighted conditions per rule after pruning. Pruning at
eps=0.1 halves a rule for about one point of score.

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
