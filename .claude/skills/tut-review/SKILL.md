---
name: tut-review
description: One-at-a-time review of the enuf-tut.html exercises. Presents each lesson's Try-it block with real output, collects the user's comment, rewrites in place, and distills each comment into a rule in docs/enuf-tut.prompt.txt. Run when the user says /tut-review or asks to review tutorial examples.
---

# tut-review: calibrate the tutorial examples, one at a time

The user is a teacher. The tutorial's exercises keep failing their
review in ways budgets do not catch: dangling referents, questions
pitched too high, steps that break their own schema. This session
converts their judgment into rules, one example at a time.

## Why this exists (context from the session that created it)

Measured failures so far, each found by the user, not by the build:
fabricated output; an exercise no flag could perform; hardest task
third of seven; an "advanced" section that scared beginners; "read the
second line" with no second line on the page. The common cause: the
author writes from memory of output, checks what is countable, and
cannot see missing referents because they already know the answer.
Rules that are checkable get kept; adjectives drift.

## Protocol

One lesson per turn. Never batch. For lesson N of 7:

1. RUN the lesson's command fresh; capture real output. Never quote
   output from memory or from the page.
2. SHOW the Try-it block exactly as a student sees it (steps 1-4 plus
   trap), with that fresh output beside it.
3. ASK for the user's comment. One or two sentences is expected.
   Do not pre-argue or pre-fix.
4. REWRITE the block per the comment. Rerun the command if the fix
   changes it. Show before -> after, compact.
5. DISTILL the comment into one rule, appended to the "Exercise
   rubric" section of docs/enuf-tut.prompt.txt, with the before/after
   pair as its exemplar. The rule must be stated so a build check or
   a cold read can test it -- no adjectives.
6. Make `make tut` pass, commit lesson N's rewrite + rule in one
   commit, then present lesson N+1.

Keep a progress line at the top of the rubric section:
`reviewed: L1 L2 ...` so the session can resume cold in a later
conversation. On /tut-review, read that line and continue from the
first unreviewed lesson.

## The bar every exercise must clear (seed rubric; the session extends it)

- Step 1 is ONE copyable line. No edit, no cd, prints immediately.
- Step 2 is the verbatim output of running step 1 today.
- Step 3 changes exactly one flag. If the test offers nothing to
  change, the test is wrong -- fix my.py, not the label.
- Step 4 (Think) sits at Bloom's Remember/Understand: answered by
  pointing at a token already on screen. Analyze/Evaluate questions
  ("which would you defend?") are banned here.
- Anchor rule: any instruction referring to output quotes it
  verbatim ("the line `[1, 2, 3, 4, 500]`"), never positionally
  ("the second line"). The build should assert quoted anchors appear
  in the captured output.
- Examples end well: a method's first appearance shows it working.

## Candidate already queued (present first, as Example 1)

Lesson 2 (`--num`): "Read the second line" names a line step 2 never
shows, and its step 3 contains no change. Candidate fix: test_num
summarizes the numeric columns of whatever --file says; step 3 becomes
`--file ~/gits/moot/classify/iris.csv --num`; Think compares two
spreads visible on screen. Run it, show real numbers, get the comment.

## Scope

Rewrites touch docs/build_tut.py (lesson dicts), my.py (if a test
needs a flag), answers.py (keep answers matching), and
docs/enuf-tut.prompt.txt (rules). Never edit docs/enuf-tut.html by
hand; it is generated. Budgets in build_tut.py stay enforced; a
rewrite that breaks one is wrong.
