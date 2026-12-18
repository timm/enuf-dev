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

## 5. An incremental index for prototypes (planned: rde2)

Searching every prototype is the slow part of rde1. The plan is a tree that
grows as rows arrive.

**An item** is `(case, centroid, (n, mu, m2), class counts, sublist)`:
- `case` is the row that started the item. It is fixed, and routing uses it,
  so old decisions never change.
- `centroid` is the member with the smallest mean distance. It is only for
  summaries and explanations.
- `(n, mu, m2)` holds the distances of the rows that reached the item.
- The class counts cover every labelled row beneath the item.

**A level** holds at most M items (say 10). A shuffled starting buffer of
about 4M rows builds the first levels, so the first few rows don't decide
everything.

**A new row:** only odd rows go down. Going down means "this item doesn't
cover you". Most rows stop at the top level.
1. Across: find the closest item at this level (a beam of 3-5 is safer than
   greedy). Test whether the row is odd using the item's stats *before* this
   row, then add the row's distance to the stats either way.
2. Not odd: the item covers the row. Stop. No label is asked for and nothing
   is stored, so memory stays low.
3. Odd: go down into that item's sublist, where its exceptions live, and
   repeat.
4. If the row is still odd where the tree ends, ask for its label:
   - same class as the closest item: count it there;
   - different class: start a new item in that sublist, as an exception
     under the item that was wrong.
   A row that is odd at the top but covered by a deeper exception is never
   asked about, so this asks for fewer labels than rde1.

**Voting:** walk down while the row is odd, and stop at the first item that
covers it. At each level, the items the walk does not enter each vote with
their whole subtree's class counts,
weighted by `1/(near + d)^2`, where `d` is the distance to the item's
`case`. At the bottom, every item votes. So every labelled row counts once,
and far rows count in bulk at their branch's distance. This replaces the
"background" that was lost when only the prototypes on the path voted
(-7 to -15 AUC in runs/rde1link).

**Cost:** about M * log_M(n) distance calls per row, for both learning and
voting. For example, with M = 10 and 1,000 rows, that's about 30 calls. rde1
needs 3 calls per prototype, which is 72 to 800+.

| RDR operation | in the tree | can it be done? |
|---|---|---|
| **find** the prototype that covers a row | go across; go down only while odd | **yes**, M * log_M(n) calls; a beam handles rows near borders |
| **ask**: is this row odd here? | z-score of `d` against the item's `(n, mu, m2)` | **yes**: the same stats serve the index and `odd` |
| **correct**: add an exception | new item one level down, under the item that was wrong | **yes**: depth = RDR's exception chain |
| **predict**: everyone votes | along the path, siblings vote with whole-subtree counts | **yes**, about M * depth work |
| **explain**: why this class? | the path from the root: "like A, but nearer B, but nearer C" | **yes**: RDR's "if A unless B unless C" |
| **patch shortlist** | the siblings at the level where it went wrong | **yes**: M candidates, already in hand |
| **old decisions never change** | the items only grow, and routing uses `case` | **yes** (routing on `centroid` would break it) |
| **snapshot / replay** | the items only grow: keep a counter, or copy the top levels | **yes** |

**Risks:**
- Greedy descent can miss the true nearest prototype near a border. A beam
  of 3-5 fixed this in runs/rde1link.
- Dense regions grow deep chains.
- Assuming a case stands for its whole subtree weakens as the subtree grows.

## 6. Results, Dec 18: rde2 -> rde3 (a growing tree, scored as a stream)

**Protocol.** RDR has no train/test split. Each row is guessed by the current
model (that guess is scored), then maybe labelled, then maybe learnt from.
Score: AUC of all guesses, per tenth of the stream (the "anytime" curve). 137
sets, 5 shuffled orders each, same streams for every learner.

**The ladder** (what changed, and the AUC over the whole stream; labels 42%):

| step | change | whole | last 10% | cpu s |
|---|---|---|---|---|
| rde1 | no tree; every prototype votes | 66.1 | 73.1 | 2541 |
| rde1, more=.5 | softer class prior | 67.9 | 73.7 | 2561 |
| rde2 | tree index; ask if odd at top; store if the VOTE was wrong | 69.4 | 70.7 | 224 |
| + fired | store if the case that FIRED (nearest) was wrong: RDR's rule | 70.4 | 72.1 | 253 |
| + deep | guess from the deepest level, not where learning stops | 70.8 | 72.5 | 301 |
| **rde3** | + beam of 5 paths to find what fired | **71.3** | **73.7** | **796** |

What mattered most, in order:
1. **RDR's own rule: add a case when the rule that fired was wrong**, not
   when the overall answer was wrong. Big sets need many fine cases; the
   vote is often right, so storing on vote errors starves the model
   (wilt 72.5 -> 80.5, car 71.8 -> 81.4, tic-tac-toe 63.4 -> 75.7).
2. **Separate the jobs of a walk.** "Go down only while odd" is right for
   learning (where to ask, where to store) and wrong for guessing.
3. **Find what fired with a beam,** not one greedy path (+1 to +4 on big sets).
4. Did not help: per-item frozen weights (first try had a bug, so untested),
   asking when odd at the deepest item, asking when the vote is unsure.

**Code:** rde3.py, 56 lines for the class, on top of enuf.

**Caution: the two scores disagree.** On the stream, rde3 ends level with
rde1. On fixed 5x2 splits it is 3 points behind (75.1 v 78.1 all rows; 71.5
v 73.1 at the knee). Why: stream AUC ranks guesses made at different times
together, so it punishes a learner whose vote scale drifts as it grows.
rde1 drifts (learning on the test half LOWERS its pooled AUC: german 73 -> 59),
rde3 (sharp votes, w=8) does not. At a fixed moment, a soft vote over ALL
items (w=2, like rde1) is better, but costs rde1's speed.

**Where rde3 still loses at a fixed moment:** sets with many symbolic
columns (churn, german). An exact vote over rde3's own items does fine there
(churn 79, german 70), so the cases are good; the index finds the wrong
ones, even with a beam of 20. Distance over all columns says little there,
so routing needs local column weights: the "per-level weights" idea.

**Bugs found on the way** (results before them were not affected):
- rde1 and rde2 both set options on enuf's shared `the`; the last import
  won. rde2/rde3 now keep their own `the`.
- With multiprocessing on macOS, workers re-import modules: arms set inside
  `if __name__ == "__main__"` never reach them. Set them at import time.

**Later the same day (fixed-moment checks on 8 hard sets, then 137):**
- Per-case frozen weights (difference list), mix=.5: +1.0 on the 8 hard
  sets (german +5.7), but on all 137 with 5x2 they HURT: 73.7 v 75.1, worse
  on 47 sets, better on 12. Not the answer in this simple form.
- A soft vote over ALL items (w=2) recovers most of the fixed-moment gap
  (diabetes 73.8 -> 79.6, churn 72.4 -> 78.9) but costs rde1's speed. Wider
  beams with soft votes only half do it (b=10, w=4: 82.5 v rde1 86.8 v exact
  about 84). Own-label-only voting does not help.
- Asking when odd for the case that fired (local, like rde1): +1.0 for 2%
  more labels; items stored then match rde1's. So rde3 does not store too
  few cases. What is left is how the approximate index decides which case
  fired: that steers both storing and voting.

**Open choices:**
1. Keep rde3 as the stream/anytime learner (fast, stable, ties rde1 there).
2. "Full surrender": rde1's rules with the tree only as a faster nearest-
   neighbour search (rde1link Beam5 last night: same AUC, 0.86x time).
3. Make the index smarter where distance on all columns says little:
   route by columns that matter locally.
