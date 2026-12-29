# Plan v2 addendum (A9–A11): label budget, texture reference on the locked events, average precision

**Author:** Thinuka Lehan Hewa Maddumage (published as Thinuka Lehan; ORCID 0009-0000-4379-1664).  
**Supervisors:** Dr. Achala Aponso (Curtin University), Maninda Edirisooriya (Informatics Institute of Technology).  
**Code:** https://github.com/ThinukaLehan/damagesar-bench  
**Written:** 28 Dec 2026. **Approved** by Dr. Achala Aponso and Maninda Edirisooriya by phone on 28 Dec 2026,
after reading this addendum. **Nothing in §4 had been run when it was approved and deposited.**

- **Adds to:** Plan v2, `docs/preregistration_v2.md` (DOI 10.5281/zenodo.25252309; tag `prereg-v2`), which amends
  the frozen plan v1 (DOI 10.5281/zenodo.24443763; tag `prereg-freeze`, commit 92fba68). This file is deposited as
  a new version of the same Zenodo record and tagged `prereg-v2-addendum` **before** any analysis below is run.
- **Why:** M. Edirisooriya's evaluation of manuscript v5 (Dec 2026) asked for a classical SAR reference on the
  confirmatory events and for average precision, and the paper needs a new, practical question beyond the
  transfer failure it reports: how many labels from a new event are needed before a frozen probe works there.
- **What does not change:** v1, Plan v2, the locked test (k01, run once on 22–23 Nov 2026) and every reported
  result. The RQ1 verdict, *inconclusive* (−0.001 AUROC, 97.5% interval −0.147 to +0.145), stays the only
  confirmatory result. k01 is not rerun. Nothing here re-tests RQ1.

## 1. Status of every analysis in this addendum

All analyses here are **post-lock exploratory (Plan v2 addendum)**, with the five rules of Plan v2 §1 unchanged:
no confirmatory verdict, every setting fixed here, every analysis reported whatever it shows, "not run" reported
with the fallback wording fixed here, and earlier results kept unchanged beside new ones.

## 2. What was known when this addendum was written (28 Dec 2026)

- Every result in manuscript v5 and the Plan v2 runs (A1–A8, D3, D3a), including the locked-regime AUROC of every
  event and encoder (k02) and the within-event AUROC of every event and encoder (D3a).
- **Seen while writing this addendum, from tile ids and labels only** (`imagefree.parquet` of k02): the number of
  tiles per event, of tiles with any damaged building, and, for random draws of k whole tiles (k = 1 to 32, 2,000
  draws), the share of draws whose tiles hold only one class and the fewest damaged buildings left outside them.
  These numbers set the budgets in A9 (k ≤ 16; at k = 32 Noto and Haiti would keep only 11 and 16 damaged
  buildings for testing). **No probe, score or AUROC of any A9 setting had been computed.**
- No texture feature of a confirmatory event had been computed. The texture features of the development and
  secondary events exist from b02 (`texture_features.parquet`).

## 3. Common rules

- Same building table, no-data rule, native resolution, frozen encoders, outline pooling with area-weighted tokens,
  and probe as v1 (logistic regression, L2, C = 1, class-balanced, lbfgs up to 5,000 iterations, standardised on
  the training rows only; a probe that does not converge is reported, not dropped).
- Features: the saved k02 features (Drive, `2026-12-16_k02_locked_regime`). The reproduction check of A6 has
  already tied them to k01.
- Training regime: **locked regime** only (each event held out in turn; its sources are the other ten labelled
  events).
- **Two stages, same code.** Stage 1 runs A9 with the five development events and Marshall as targets. The code is
  then frozen (its commit is recorded in the run log) and stage 2 runs it unchanged with the five confirmatory
  events as targets. Any change between stages is a deviation (§6), dated, with its reason.
- Code is unit-tested on synthetic data first and runs only from a commit that contains the tag
  `prereg-v2-addendum`; each notebook refuses to start otherwise.

## 4. Analyses

### A9 Label budget: how many labelled tiles of the target event are needed

**Question.** Probes trained on other events often fail to transfer. If a responder labels k whole tiles of the
new event, how quickly does a frozen probe recover, and do the other events' labels still help?

**Feature sets.** Satellite DINOv3 ViT-L/16 and ImageNet ViT-B/16 (the RQ1 pair), and the image-free geometry
control (four features). The web DINOv3 ViT-L and DINOv3 ViT-B are run only if the timing rule below allows; if
they are not run, this is reported.

**Budgets and draws.** k = 1, 2, 4, 8, 16 tiles; 20 draws per event and k. Draw d uses
`numpy.random.default_rng(1000·k + d)` to choose k tiles of the target event uniformly without replacement; the
same draws are used for every feature set and setting.

**Settings per draw (paired: all are scored on the same test tiles, the target's tiles not drawn).**

- **S0, source-only:** the probe trained on the ten source events (no target labels).
- **S1, target-only:** the probe trained on the k labelled tiles only. If those tiles hold only one class, S1 is
  *not fittable* for that draw; the share of such draws is reported.
- **S2, source + target:** the probe trained on the source events plus the k labelled tiles, with one class weight
  per class computed over all training rows (the v1 rule). S2 is warm-started from S0's coefficients; the problem
  is convex, so this changes only the run time, not the solution; this is checked on synthetic data before the
  run (AUROC of warm-started and cold-started S2 within 0.001), and if it fails S2 is fitted from a cold start.
- A draw is *not evaluable* if its test tiles hold fewer than 10 damaged or 10 intact buildings; this is reported.

**Metrics.** AUROC (main) and average precision with the test prevalence. Per event and k: the median and the
10th–90th percentile over draws. The reference ceiling is the event's D3a within-event AUROC (5-fold balanced
tile folds, the same features).

**Readings, fixed now.**

1. *Tiles needed:* for each event and feature set, the smallest k at which the median S2 AUROC is within 0.05 of
   the D3a ceiling; "> 16" if none. Reported for all 11 events. A secondary reading with 0.02 (the v1 smallest
   worthwhile gain) in place of 0.05 is reported beside it.
2. *Do the other events help?* (S2 − S1, draws where S1 is fittable): "helps" if the median is above 0 in at least
   4 of the 5 confirmatory events at a given k, "hurts" if below 0 in at least 4 of 5, otherwise "mixed".
3. *Does the image matter once labels exist?* Satellite ViT-L − ImageNet ViT-B, and each encoder − image-free, on
   S2 at k = 16 over the 5 confirmatory events: event-level t-interval at 97.5% and the v1 decision table, labelled
   post-lock exploratory.
4. *Gain over source-only:* median S2 − S0 per event and k.
Wording of the outcome is fixed by these readings: e.g. "about k tiles bring the probe within 0.05 of the
within-event AUROC" or "16 tiles do not close the gap", "other events help / hurt / mixed".

**Timing rule.** A timing run on one development event (Libya) with the satellite ViT-L precedes stage 1. If the
projected time of stage 1 + 2 for the three main feature sets exceeds 12 hours of Colab CPU, draws are reduced to
10 for every event and setting (fixed now); the other two encoders are added only if the projection with them
stays under 12 hours. The notebook saves each finished event and resumes after a disconnect; a resumed run uses
the same draws and is not a deviation.

**Caveats, stated in advance.** Tile budgets are not the same share of each event (41 tiles in Noto, 994 in
Türkiye). Random tiles are a simple model of a responder, who would choose areas. The within-event ceiling is a
5-fold estimate, not an upper bound.

### A10 Texture reference on the locked events (M. Edirisooriya, v5 evaluation)

- **Features:** the b02 texture pipeline, unchanged (`baselines/texture.py`: nine intensity and seven GLCM
  statistics, 32 levels, four directions, distance one; footprint, and footprint + 32 m square), extracted for the
  five confirmatory events; development and secondary events use the saved b02 features. Building keys and counts
  must equal k02's building table; if not, the difference is reported and only matching buildings are used.
- **Model:** random forest, 300 trees, minimum leaf 5, `max_features="sqrt"`, balanced subsample weights, seed 0;
  no tuning.
- **Regime:** locked regime (sources = the other ten labelled events).
- **Reported:** per-event AUROC and AP with 95% tile-cluster bootstrap intervals (2,000 replicates, seed 0) for all
  11 events; and, on the 5 confirmatory events, satellite ViT-L − texture and ImageNet ViT-B − texture (97.5%
  t-interval, decision table, post-lock exploratory), using the saved k02 scores for the encoders.

### A11 Average precision for the locked tables (no new fits)

- AP with each event's prevalence for every setting of the locked-test tables, from the saved k01/k02 fold scores,
  with 95% tile-cluster bootstrap intervals. Reported beside AUROC; no verdict depends on it.

## 5. Order of work

1. Supervisors approve this addendum.
2. Deposit on Zenodo as a new version of the pre-registration record; tag `prereg-v2-addendum`.
3. Code and tests on synthetic data (branch `feat/label-budget`).
4. A11 (saved scores).
5. A10 texture extraction and forest.
6. A9 timing run, stage 1, freeze, stage 2.
7. Results into the paper, all labelled post-lock exploratory.

## 6. Deviations from this addendum

Any change after the `prereg-v2-addendum` tag is listed here with its date and reason.

- **X1 (29 Dec 2026, before any A9-A11 run; clarification, no setting changed).** A9 takes the reference ceiling
  from the D3a table, which has rows for the four encoders only (all 44 rows included; only their inclusion was
  looked at, no value). The image-free control has no D3a row, so its ceiling is computed in the A9 stage-1 run
  with the D3a code unchanged (balanced tile folds, 5 folds, at least 10 damaged and 10 intact buildings per test
  fold, otherwise left out), before any A9 probe of a target event is fitted. A (feature set, event) without a
  ceiling gets the reading "no ceiling". The timing run's probes (Libya) are used for timing only and are not A9
  results.

- **X2 (29 Dec 2026; memory only, no setting or result changed).** The first A9 stage-1 run (commit 7c43d58,
  started 07:38 Colombo time) wrote the warm-start check (passed: warm and cold AUROC equal), the timing run
  (projected 12.6 h for 20 draws, so 10 draws by the fixed rule; optional encoders not added) and the image-free
  ceiling, and then the Colab kernel restarted at 07:45, out of memory, during the first source-only fit, before
  any target-event row was saved. The code was changed so that each fit builds only its own float64 training
  matrix from the stored float32 features (an exact cast, as before) and standardises it in place, and memory is
  released between fits. On synthetic data the new code gives the same rows as commit 7c43d58 to the last digit.
  Stage 1 is rerun from the new commit in the same run folder; the warm-start check is run again, and the saved
  timing decision (10 draws) and image-free ceiling are reused. Stage 2 must run from the new commit.
