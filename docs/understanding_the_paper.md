# Understand the paper in 1–2 hours — the six numbers (strict version)

Written 2026-11-29, replacing the 2026-11-25 guide. The old guide taught the
numbers from the leaky split (Magpie 0.086, site-aware 0.733, no-B 0.683,
MEGNet 0.561, tungsten conformal 0.690). Those numbers are still correct for
the experiment they actually ran — the old split only held the element out at
the B site — but they are NOT the unseen-element numbers, so do not learn
them as the paper's story. Every number below is from the strict split, run
by Muhammad in Colab on 2026-11-29 and verified.

No code in this file. The rule agreed with Muse: you do NOT need to write code,
know the maths inside XGBoost, memorise syntax, or fix errors. "Just enough" for
each result is four things: (1) what goes in, (2) what the test does in one plain
sentence, (3) what comes out and what it means chemically, (4) why this test.

Your chemistry is already the hard part. A perovskite is BX6 octahedra sharing
corners, with A sitting in the holes — that is coordination chemistry you already
know. The tolerance factor and octahedral factor are ionic-radius rules from your
own field. A MOF is a metal node + linker framework; a perovskite is the same idea,
simpler. The ML is only a tool on top of that.

How to use this file: read one number (about 10 minutes), then close the file and
say it back in your own words, as if explaining it to a classmate. If you can do
all six, you are ready — that is the gate, not the code.

## The one question the whole paper asks

Can a model predict a perovskite that contains an element it has never seen?
A random test only checks familiar crystals. Discovery is about new ones, so the
paper hides one whole element at a time (52 tests, 364 crystals each) and asks the
model to predict it. The strict version of the test is the honest one: the
held-out element is removed at BOTH seats — it must not appear at the A site
either — so no A/B-swapped twin of a test crystal remains in training.
Everything below is an answer to that question.

## 1. The ceiling — 0.543

- **What goes in:** Magpie numbers for 18,928 crystals, and their formation energies.
  Magpie only sees the ingredients (the composition), not which seat each atom sits in.
- **What the test does:** two crystals can have the same ingredients but the A and B
  atoms swapped between seats. The model sees them as identical; reality gives them
  different energies.
- **What comes out:** even a perfect model that only sees ingredients can score at
  most R² 0.543 on this data. R² is just "how much of the ups and downs the model
  explains" — 1.0 is perfect, 0 means guessing the average.
- **Why this test:** so nobody reads a low score as "our model is bad". The limit is
  built into the data itself, not into our model. Another group (Asaria) found the
  same limit independently, in different units — that makes it stronger, not weaker.
- **Say it back:** why can no ingredient-only model ever score above 0.543?

## 2. The new Magpie result — 0.436, not 0.086

- **What goes in:** the same Magpie numbers, nothing else.
- **What the test does:** the strict test — hide one element completely (it appears
  at neither seat in training), train on the other 18,207 crystals, then ask for
  the 364 hidden ones. Do that for all 52 elements, with three different random
  seeds.
- **What comes out:** pooled R² **0.436 ± 0.004** across the three seeds
  (0.438, 0.431, 0.439). That is 80% of the 0.543 ceiling. The old number, 0.086,
  came from the leaky split, where the held-out element stayed in training at the
  A site and 98.1% of test crystals had their swapped twin in training. The twin
  was poison, not help: its energy belongs to a different B-family, so it pulled
  the model towards the wrong family's average. Under the strict test Magpie does
  NOT collapse — it predicts each new element's *average* energy well. What it
  cannot do is rank crystals *inside* one element's family: per-family mean R² is
  −0.27, only 21 of 52 families positive, best Li 0.577, worst Ta −2.247.
- **Why this test:** this is the discovery question, asked honestly. A random split
  would have hidden the failure, and the leaky split understated Magpie.
- **Say it back:** what is the difference between "predicts a new element's
  average well" and "ranks crystals inside that element's family" — and which
  one does Magpie fail at?

## 3. The fix — site-aware 0.728

- **What goes in:** Magpie, plus each site's own physics — A, B and X each get their
  own ionic radius, electronegativity, and so on — plus the two textbook rules you
  already know, tolerance factor t and octahedral factor mu.
- **What the test does:** the same strict hide-one-element test as in (2), nothing
  else changed.
- **What comes out:** pooled R² **0.728 ± 0.001** across three seeds
  (0.728, 0.727, 0.729). Per metal: 45 of 52 families positive, best Ni 0.748,
  worst Cr −1.917 (chromium still fails — say so honestly). The gain over Magpie
  is almost all within-family ranking: site-aware's per-family mean R² is +0.37
  (median +0.49), against Magpie's −0.27 (median −0.25).
- **Why this test:** it shows the fix is the *representation*, not a fancier model.
  Give the model the seats, not just the ingredients, and the same simple model
  transfers. The old 0.733 was the leaky-split value; the strict value is
  essentially the same, so the site-aware score was real all along.
- **Say it back:** what changed between 0.436 and 0.728 — the model, or what the
  model was allowed to see? And what exactly does site-aware add that Magpie
  cannot do?

## 4. The surprise — no-B ablation 0.731

- **What goes in:** the site-aware features with all B-*site-specific* features
  removed — no B one-hot, no B physics, no t/mu (they need the B radius). Only A
  and X are given explicitly. Call it the "no-B-site-specific-feature ablation",
  NOT "no B information": Magpie still carries B in aggregate form, so B is not
  fully deleted.
- **What the test does:** the same strict hide-one-element test again.
- **What comes out:** pooled R² **0.731 ± 0.001** across three seeds
  (0.732, 0.730, 0.731) — a hair *above* site-aware on every seed. B-site physics
  adds **−0.003 pooled: nothing**. The old story ("B adds +0.050") is withdrawn;
  it was a leaky-split artefact. But it is metal-dependent: B physics helps
  tungsten (+0.23: 0.238 vs 0.010 without B), tantalum (+0.51) and manganese
  (+0.55), and hurts chromium (−2.31: −1.917 vs +0.395 without B), lithium
  (−0.75) and rhenium (−0.19).
- **Why this test:** it locates the gain. Most of the fix comes from naming A and X
  explicitly (site resolution), not from B physics. B physics helps the hard heavy
  metals and hurts chromium.
- **Say it back:** if B numbers add nothing pooled, what is actually doing the work
  — and why does tungsten still need them?

## 5. The graph model — MEGNet 0.559 (strict)

- **What goes in:** the crystal structures themselves, fed to a pretrained graph
  network (MEGNet) trained on 133,420 Materials Project structures. It was never
  trained on our data.
- **What the test does:** ask it to predict our crystals, element by element, on
  the same strict split. Its raw scores look catastrophic (R² −77.8) only because its
  energies use a different oxygen reference — a scale difference, not a failure.
  After one straight-line rescaling, fitted on target-domain data, the honest
  number is R² **0.559** (leaky split: 0.561, so the strict change is −0.002),
  ranking (Spearman) 0.752. Call it "pretrained MEGNet with target-domain affine
  calibration", NOT "zero-shot": the score comes after a calibration fit, so
  "zero-shot" is the wrong word.
- **What comes out:** 0.559 beats Magpie-only (0.436) by a wide margin, but it does
  NOT beat our site-aware model (0.728), and it does not even beat the no-B
  ablation (0.731). Structure alone does not close the gap that site resolution
  closes. The number is also an upper bound: 6.2% of our crystals share a formula
  with Materials Project, so MEGNet may have seen some of them.
- **Why this test:** reviewers always ask "did you compare with a graph model?"
  Now the answer is in the paper, on the same hard test, with the scale warning
  stated first so nobody panics at −77.8.
- **Say it back:** why is the raw −77.8 not the real result, and what does 0.559
  vs 0.728 actually prove?

## 6. The uncertainty — strict conformal, range 0.808–0.992

- **What goes in:** the tuned XGBoost model plus conformal intervals — instead of
  one number, the model gives a range ("0.30, plus or minus 0.19") chosen so the
  true value should fall inside it 90 times out of 100.
- **What the test does:** check that 90% promise twice — on random crystals, and
  on an element the model never saw, now with the strict masks (the element absent
  from training *and* calibration, at both sites).
- **What comes out:** on random crystals coverage is 0.899 — the promise holds.
  Under strict shift it is metal-dependent: Te 0.937, Mg 0.953, Re 0.904,
  Zn 0.992, Ga 0.989, Co 0.953, Mn 0.912, W 0.874, Ta 0.808. The old story was
  "three failures" (Re 0.632, W 0.690, Ta 0.745); under the strict split it is
  **one clear failure (Ta 0.808) and one near-miss (W 0.874)**. The leak was
  hurting conformal too. But the intervals still do not widen where the model is
  worse: widths stay 0.362–0.380 eV/atom, and Ta's interval (0.368) is narrower
  than zinc's (0.380). Coverage is not accuracy — rhenium covers at 0.904 while
  its point R² is −1.005, so say both numbers together.
- **Why this test:** a screening tool that says "I'm 90% sure" must be checked on
  the new metals it will actually be used for, not only on familiar ones.
- **Say it back:** the Te intervals cover 94% of the time — does that mean the
  model predicts Te well? Why not?

## The rest of the paper in three lines

- Band gap: 96.1% of gaps are zero, so classify metal vs non-metal first (it ranks
  well but finds only 8.0% of non-metals at the usual 0.5 threshold — 59 of 735),
  then regress only the 735 real gaps. The best threshold, 0.2 (F1 0.528), is now
  backed by nested selection: all five folds chose 0.2 on their own, optimism
  exactly 0.000, so Table 3 stands.
- SHAP (which features the model leans on) vs ablation (what happens when you
  remove them) are different questions. SHAP says Magpie still carries 42% of the
  credit on unseen metals; the ablation says Magpie alone scores 0.436. Both are
  true: the same Magpie signal becomes usable only once A and X are resolved.
- Nothing here claims a new solar material or a stable material: no
  energy-above-hull data, DFT gaps only, one synthetic grid, three seeds.

## Your 1–2 hour plan (in this order)

1. The question (5 min) — section above.
2. The ceiling 0.543 (10 min) — number 1.
3. Magpie 0.436 and the fix 0.728 (15 min) — numbers 2–3.
4. The no-B result 0.731 (10 min) — number 4.
5. MEGNet 0.559 and strict conformal 0.808–0.992 (15 min) — numbers 5–6.
6. Read the plain-English summary at the top of `paper_draft_v3.md` and explain
   each number back in your own words (rest of the time).

## Where to learn the ML words (your order: Python, then libraries, then ML)

- **ML basics, plain English:** StatQuest with Josh Starmer (YouTube) — *Random
  Forest*, *XGBoost / gradient boosting*, *train/test split*, *R-squared*,
  *overfitting*. 10–15 minutes each.
- **ML for materials:** Taylor Sparks, "Materials Informatics" playlist
  (https://www.youtube.com/playlist?list=PLL0SWcFqypCl4lrzk1dMWwTUrzQZFt7y0) —
  start with lectures 1, 7, 8, 9, 11, 17 and 20. Lecture 20 is literally
  "Can we extrapolate to extraordinary materials?" — this paper's question.
- **Just enough Python:** Data School (Kevin Markham, YouTube) — pandas,
  train/test split, scikit-learn basics.
- **Python foundation course:** the Google Data Analytics certificate — it was
  upgraded from R to Python (Course 7 is now "Introduction to Data Analysis
  Using Python": Python, pandas, NumPy, matplotlib), so it now fits the
  Python + pandas foundation the Colab cells use. Taylor Sparks + this project
  supply the materials-ML part no generic course teaches.
- **Later, for depth:** Andrew Ng's Machine Learning Specialization (Coursera),
  Coursera's Materials Data Sciences and Informatics, 3Blue1Brown's neural
  network series.

## Still open before submission (not for this study session)

- Read draft v3 (`workspace/perovskite/paper_draft_v3.md`) — the rewrite around
  the strict numbers, with an appendix listing every changed claim and why.
  Check it against this guide: if a number here and a number there disagree,
  stop and ask, do not guess.
- Repo update: the strict result files and the five new cells are on Drive and
  in the workspace, not yet in the repo. A reviewer checking reproducibility
  would find the strict numbers have no code behind them yet.
- The one-line Figure 7 fix from 28 November is still open, awaiting your answer.
- Supervisor read, journal pick (Digital Discovery first, MLST second),
  similarity check, and the final pre-submission literature pass.
- Author names / affiliations, repo link, funding.

## What changed from the old guide (so you can see it plainly)

- Magpie on a new element: 0.086 → **0.436 ± 0.004**. The old test leaked; the
  new test is strict. Magpie does not collapse — it fails only at ranking
  inside a family.
- Site-aware: 0.733 → **0.728 ± 0.001**. Essentially unchanged — that score
  was real.
- No-B: 0.683 → **0.731 ± 0.001**. B-site physics adds −0.003 pooled, not
  +0.050. The old "+0.050" claim is withdrawn.
- MEGNet: 0.561 → **0.559**, and the name changes from "zero-shot" to
  "pretrained MEGNet with target-domain affine calibration".
- Conformal: three failures (Re 0.632, W 0.690, Ta 0.745) → one failure
  (Ta 0.808) plus W at 0.874; range 0.632–0.984 → **0.808–0.992**.
- Band-gap threshold: F1 0.528 now backed by nested selection, optimism 0.000.
- The old "leak alarm at 0.60 / four checks" story is retired — the strict
  52-family run supersedes the 8-family diagnostic.
