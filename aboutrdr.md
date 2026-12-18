# About RDR: what we keep, what we lose

Ripple-down rules (RDR): when a case is wrong, add a small exception
right where it went wrong. Never edit what is already there.

- **RDR0-RDR2**: a tree of exceptions. One leaf answers.
- **RDR3**: the same tree, but every leaf votes, closer ones count more.
- **No tree** (`rde.py`, tried on 10 SE data sets so far): a plain list of
  prototypes. The nearest one learns, they all vote. A prototype is the
  average of the rows it got right, plus counts of the classes it saw.

> Keep a few good examples, and add one when you're wrong.

The "no tree" columns are reasoning, not results. The one thing measured
so far is AUC: dropping the tree made little difference on those 10 sets
(all rows: RDR3 70.9, RDE 71.3; at the knee: 65.6 for both).

## 1. Can an old right answer change?

Classic RDR keeps the case that created each rule (its *cornerstone*),
and a new exception must not capture that case.

| version | can it change? | if there is no tree |
|---|---|---|
| classic RDR | cornerstones: **no**. Others: only in the patched leaf | No rules to freeze. We could still store one cornerstone per prototype and recheck them all after each change |
| RDR0-RDR2 | **yes**: tests are frozen, but we never check the cornerstone, and bins shift as the mean and sd move | No tests to freeze, but bins still shift, and prototypes drift as they average in rows |
| RDR3 (all vote) | **yes, anywhere**: each new prototype adds a vote to every answer | The same: the vote is what spreads the change, not the tree |
| nearest prototype decides | (already has no tree) | **yes, mostly nearby**: a new prototype takes over only the space around it |

So dropping the tree costs RDR3 little here: voting had already given up
the guarantee. The choice is *who answers*: the nearest (changes stay
local) or everyone (better AUC).

## 2. Which RDR properties survive?

| property | in RDR3? | if there is no tree |
|---|---|---|
| fixes are cheap: look at one spot | **yes** for learning | **yes**, but finding the spot means checking every prototype (typically 9 at the knee, 30 with all rows) |
| no separate build and maintain phases | **yes** | **yes**, and simpler: "maintain" is nudge one or add one |
| new knowledge is a difference from an old case | **yes**: it picks the split | **not needed to learn**, as we just add the row. Needs the contrast in section 3 to say *why* |
| fixes are local | **no**, once everyone votes | **no** with voting; **mostly** if the nearest decides |
| easy to explain: "this rule, except when..." | **changed**: "most like these prototypes" | the same, with nothing else to fall back on. Section 3 is the way to get a short "because" |
| weakness: order matters, knowledge repeats | **still there** | order still matters. Repeats should be easier to fix: near-identical prototypes of one class can be merged, with no branches to repair |

## 3. Quick patches: show a short list

In RDR, the oracle (the human expert) sees the new case beside the old
one, with a short list of differences, and picks the ones that matter.
We can do that with prototypes, in two ways.

**a. Old prototype v new row.** RDR1 already ranks every column by
`gap * weight` (how far the new row is from the prototype, times how well
the column separates the classes), then silently takes the top one.
Show the top 5 instead and let the oracle choose.

**b. One class v another**, using `planner` from `enuf.py`. It scores
each (column, range) by how much more the best rows use it than the rest.
Swap best/rest for *class we want / class we said*, with y = 0 for the
first and 1 for the second, and the score becomes

    share of wanted class in this range  -  share of said class

(times a constant). Ranges both classes share cancel out, and the few
left are the explanation:

    You said: healthy.   Should be: sick.   What matters? (made-up example)
      1. glucose = 6..7   sick 61%, healthy 12%
      2. age     = 5..7   sick 48%, healthy 20%
      3. mass    = 6..7   sick 40%, healthy 19%

| step | classic RDR | prototypes |
|---|---|---|
| show | differences from the cornerstone | top ranges from (a) or (b) that the new row has |
| oracle picks | conditions for the new rule | ranges that matter |
| patch | a new exception | a new prototype that counts the picked columns more |
| check | cornerstone still right? | all cornerstones still right? |

**Watch out for:**

- `planner` was built to say *what to change* to get a better result.
  Here we borrow its scores to say *what differs*. Those are not the
  same claim: a difference is not a cause.
- A leaf has only about 2.5 labels, too few to score ranges. So pool the
  counts over all prototypes of a class.
- Prototypes store a mean and sd per numeric column. (b) also needs
  counts per bin: 8 small numbers per column, still no stored rows.
- With no oracle, taking the top one automatically is what RDR1 does now.

## 4. To test

1. RDR3 without the tree: same AUC on all 137 sets? (So far: yes, on 10.)
2. How often do old right answers flip, in each version?
3. Drop or merge prototypes with a poor record: better, or just smaller?
4. How often is the column that matters in the top 5?
