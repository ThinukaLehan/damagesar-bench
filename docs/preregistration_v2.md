# Pre-registration amendment (Plan v2): post-lock exploratory analyses

**Author:** Thinuka Lehan Hewa Maddumage (published as Thinuka Lehan; ORCID 0009-0000-4379-1664).
**Supervisors:** Dr. Achala Aponso, Maninda Edirisooriya (Informatics Institute of Technology).
**Code:** https://github.com/ThinukaLehan/damagesar-bench

- **Amends:** the frozen analysis plan v1, `docs/preregistration.md`, deposited on 22 Nov 2026
  (DOI 10.5281/zenodo.24443763; git tag `prereg-freeze`, commit 92fba68). This file is deposited as a new version
  of the same Zenodo record and tagged `prereg-v2`. Date, DOI and supervisor approval are recorded in
  `docs/FREEZE.md`.
- **Why:** two supervisor reviews of manuscript v10 (Dr. Aponso; M. Edirisooriya, 8 Dec 2026) asked for further
  analyses and found one error in a v1 method (§3, E1). Every analysis below is fixed here before it is run.
- **What does not change:** v1 and the locked test (k01, run once on 22–23 Nov 2026) stay as they are. The RQ1
  verdict, *inconclusive* (satellite DINOv3 ViT-L − ImageNet ViT-B: −0.001 AUROC, 97.5% interval
  −0.147 to +0.145), stays the only confirmatory result. Nothing in this plan re-tests RQ1 or replaces k01.

## 1. Status of every analysis in this plan

All analyses here are **post-lock exploratory (Plan v2)**:

1. The confirmatory events' labels were opened by k01, so no result on them can be confirmatory again.
2. No analysis below reports a verdict as confirmatory, a replication or evidence for RQ1.
3. Every setting is fixed in this plan. No setting is chosen after looking at confirmatory labels, and no
   threshold, layer, buffer or model is tuned on them. Any later change is listed as a deviation in §7, with its
   date and reason.
4. Every analysis listed in §4 is reported whatever it shows. If an analysis cannot be run, it is reported as
   not run, and the fallback wording fixed for it here is used instead.
5. The original k01 and development-phase results are kept and reported unchanged beside any corrected or added
   result, with the chronology stated.

## 2. What was known when this plan was written (15 Dec 2026)

The k01 outputs in `paper/locked_results/` and the run folder `04_outputs/runs/2026-11-22_k01-locked-confirmatory-test/`:

- Per-event RQ1 gains (satellite ViT-L − ImageNet): Bata +0.085, Haiti −0.126, Morocco +0.073, Noto −0.071,
  Türkiye +0.035. Mean AUROC on the five confirmatory events: satellite ViT-L 0.575, ImageNet 0.576,
  DINOv3 ViT-B 0.528, satellite ViT-L 10 m ring 0.548, image-free 0.527.
- The pre-registered supporting evidence (v1 §5): per-event tile-bootstrap intervals (`rq1_per_event.csv`),
  satellite ahead in 0 of 5 events, ImageNet ahead in 1 (Noto), one-sided sign-flip p = 0.53.
- RQ3 (label-free prevalence): abstained on 5 of 5 events (source TPR − FPR 0.02 < 0.2).
- Exploratory comparisons, all inconclusive. Building − 10 m ring (satellite ViT-L) was +0.027
  [−0.009, +0.063].
- `fold_scores.parquet` holds the held-out score of every kept building of all 11 labelled events for the five
  k01 settings. Each probe trained on the other 10 labelled events (`probe_fits.csv`).
- **Seen while this plan was written (15 Dec 2026), from the saved k01 scores:** RQ1 was recomputed from
  `fold_scores.parquet` as a check (−0.0009, interval −0.147 to +0.145, as in k01), and the per-event satellite
  ViT-L − ImageNet differences of the six non-confirmatory events in the locked regime were seen: Beirut −0.307,
  Congo +0.029, Hawaii +0.138, La Palma +0.003, Libya +0.052, Marshall −0.358 (11-event mean −0.041). A4
  reports them; nothing in this plan was chosen from them.
- **Not kept:** the k01 encoder features were written to the Colab session disk and not to Drive. Any analysis
  that needs features of the confirmatory events must extract them again (§4, A6).

Development-phase results (p02–p05, g01, c301, b01, b02; p06 has not been run) are listed in v1 under *Development-phase results known
at the freeze*.

## 3. Errors and open items found after the freeze

| Id | What | Found | Effect | Action |
| -- | ------------------------------------------------ | ----------------- | ------------------ | ------------------ |
| E1 | **C3 source scores were not nested.** `recal/prevalence.estimate_all` calibrates target *e* on the other events' held-out scores. Each of those scores came from a probe trained on every other event, *e* included, so *e*'s labels reached the calibration indirectly. This affects the development gate (c301) and RQ3 in k01. | M. Edirisooriya's review, 8 Dec 2026; confirmed in the code and the k01 outputs on 15 Dec 2026 | The gate failed and RQ3 abstained 5 of 5, so no claim rests on C3. The method was still not as described. | A2: nested version, a test, rerun. Originals kept and marked as affected. |
| E2 | v1 says r01 "is rerun on the frozen commit"; it has not been since its last pass (172 of 172, 22 Nov 2026, commit 561ac2f), before p04, g01, b02 and p05 were added. | Review, 8 Dec 2026 | Development numbers added after r01 are checked by their own runs only. | R1: clean r01 run before submission. |
| E3 | The 31 Oct 2026 audit notebook was never added to the repository, so the tag `audit-2026-10-31` does not exist. | 15 Dec 2026 | The disclosure in v1 §7 cannot be checked against code. | R2: add the notebook, if it can be recovered, and tag it; otherwise state that it is not available. |
| E4 | k01's first run ran out of memory (12.7 GB) before writing any result. It was rerun unchanged from the same tag on a 51 GB runtime. Colab dates are UTC, so the rerun wrote into the folder dated 2026-11-22. | 23 Nov 2026 (logged) | None on the result; no output of the first run existed. | Stated in the paper and in the fold ledger (A1). |
| E5 | v1 spells the supervisor's surname "Aponsu"; the correct spelling is **Aponso**. The author is listed as "Thinuka Lehan Hewa Maddumage" in v1 and "Thinuka Lehan" in the paper. | Reviews | Name consistency only. | Corrected in this version's Zenodo metadata; the paper states both forms once. |
| E6 | The docstrings of `probe/logistic.py` and `run.py`, and one sentence that `run.py` writes into development-phase reports, still name the old freeze date (10 Jan 2027). | 15 Dec 2026 | Wording only: the code reads `freeze_date` from `configs/events.yaml`. | Fixed with the Plan v2 code. |

## 4. Analyses

Common rules unless stated otherwise:

- Same building table, no-data rule, native resolution, frozen encoders, area-weighted token pooling and probe as
  in v1 (logistic regression, L2, C = 1, class-balanced, standardised on the training events only).
- **Training regimes:** *development regime*: development events held out, probes trained on development events
  plus Marshall (as in p02–p05). *Locked regime*: every labelled event held out, probes trained on the other 10
  (as in k01). Every result names its regime. The two regimes are never mixed in one comparison.
- **Statistics:** the v1 engine (`stats/`). Event-level t-interval over per-event gains and the v1 decision table.
  Level **95%** for development-regime comparisons (as in the development phase) and **97.5%** for comparisons on
  the confirmatory events (as in k01). Tile-cluster bootstrap with 2,000 replicates, seed 0. Exact sign-flip.
- **Code:** each analysis is implemented and unit-tested on synthetic data before it is run, and is run from a
  commit that contains the tag `prereg-v2`. Its notebook refuses to start otherwise, as k01 did.

### A1 Fold and provenance ledger (no new results)

- **Output:** `fold_ledger.csv` with one row per (run, held-out event): run id, regime, held-out event and role,
  training events, buildings, positives, excluded buildings by reason, input-file hashes, weights revisions, git
  commit, date (UTC and Asia/Colombo).
- **Runs covered:** every run folder in Drive with saved held-out scores (p02b, p03, p04, p05, g01, b01, b02, k00,
  k01) and every Plan v2 run. A folder whose scores are not in the fold-scores format is listed as skipped.
- **Automated assertions (test suite and notebook):**
  1. the held-out event is never in its probe's training events;
  2. every building appears in exactly one event, and the tile ids of different events are disjoint;
  3. the georeferenced bounds of tiles of different events do not overlap (checked from the tile geotransforms);
  4. the scaler and probe are fitted on training rows only (checked by refitting one fold per run on its
     training rows and comparing the refitted held-out scores with the saved ones, to within 10⁻³, for p02b,
     p03, p04 and k02, whose features are kept on Drive);
  5. the image-free features use footprint geometry only (no class field);
  6. in every C3 calculation, no probe that produced a source score was trained on the target event (A2).
- **Reconciled timeline** in one table: 31 Oct audit; 9 Nov label lock in code; 22 Nov plan deposit and tag;
  k01 first run (memory stop) and rerun; Plan v2 deposit and tag.
- **Stated as unknown:** whether any BRIGHT scene is in the pretraining data of the satellite DINOv3 model
  (SAT-493M is not public).

### A2 Nested label-free recalibration (corrects E1)

- **Rule:** for target *e* and each source event *s* (development events and Marshall, *s* ≠ *e*), the source
  scores of *s* come from a probe trained on the regime's training set without both *e* and *s*. Platt
  calibration (unweighted labels, as in v1) is fitted on the pooled source scores. The target's scores are its
  ordinary held-out scores (probe trained without *e*), recomputed from the same features as the source scores;
  they must equal the saved ones (p03 in the development regime, k02 in the locked regime) to within 10⁻³
  (identical when the library versions match; a newer solver can move scores slightly). The v1 estimators,
  abstain rule (TPR − FPR < 0.2 at 0.5, or EM and BBSE apart by more than 50% of the larger) and gate are
  unchanged.
- **Features:** the cached development-phase features for the development regime; the k02 features (A6) for
  the locked regime, so the locked part runs after A6.
- **Runs:**
  1. development regime, DINOv3 ViT-B outline (the gated setting) and ImageNet outline: the C3 gate re-evaluated;
  2. locked regime, satellite ViT-L outline on the five confirmatory events (RQ3 rerun), plus ImageNet and
     DINOv3 ViT-B.
- **Added sensitivity (not part of the gate):**
  - *soft BBSE*: π̂ = (q̄ − m₀) / (m₁ − m₀), where q̄ is the mean calibrated target posterior and m₁, m₀ are the
    mean calibrated source posteriors of damaged and intact buildings (abstain if m₁ − m₀ < 0.2);
  - *hard BBSE at a source-chosen threshold*: the threshold that maximises TPR − FPR on the nested source scores.
- **Reported per target:** source events, threshold, source and true prevalence, TPR and FPR, EM (with
  iterations and whether it ends at 0 or 1), BBSE, soft BBSE, abstain reason, absolute and relative error,
  baseline error. Also the mean source score of each class per source event, as a check of the label-shift
  assumption.
- **Limitation stated:** the target model (trained without *e*) differs from the source models (trained without
  *e* and *s*).
- **Fallback:** if the nested version cannot be run, the label-free claim is withdrawn and C3 is reported only as
  a failed, flawed protocol.

### A3 Decision metrics from saved scores (no new fits)

- **Inputs:** held-out scores of the development regime (p03 and p04 run folders) and of the locked regime (k01
  `fold_scores.parquet`), every setting each run holds.
- **Per event and setting:**
  - kept buildings, positives and prevalence;
  - average precision, with prevalence as its chance level;
  - precision and recall among the 10% highest-scored buildings (an illustrative inspection budget);
  - balanced accuracy at 0.5 and, for the settings A2 covers, at A2's source-chosen threshold;
  - Brier score of the raw probe output and, for the settings A2 covers, of the nested Platt-calibrated output;
  - a reliability diagram (10 equal-count bins).
- **Across events:** mean and SD over events; no verdict.
- **Destroyed-only check** (Dr. Aponso, minor 6): AUROC of destroyed against intact buildings (damaged-only
  buildings left out), same scores, for events with at least 100 destroyed and 100 intact kept buildings:
  Bata, Congo, Hawaii, La Palma, Libya, Marshall, Noto and Türkiye. Beirut (25 destroyed),
  Haiti (9 destroyed) and Morocco (7 destroyed) are left out.

### A4 Locked-test tables from saved outputs (no new fits)

- **Paired RQ1 table:** the five per-event differences with their 95% tile-bootstrap intervals, the paired DeLong
  values and the one-sided sign-flip p. All of these were pre-registered in v1 and computed by k01; they are
  only tabulated here.
- **Reproduction:** RQ1's estimate, interval and verdict recomputed from `fold_scores.parquet` alone; they must
  match `comparisons.csv` to 4 decimals.
- **Leave-one-event-out influence:** the RQ1 mean with each confirmatory event left out (descriptive).
- **Random-effects summary** (Dr. Aponso, M1): Hartung–Knapp with the DerSimonian–Laird τ² (the tested
  `stats.event_level.hartung_knapp`). The within-event variance is (bootstrap interval width / 3.92)². Reported
  at 97.5% beside the frozen t-interval; descriptive only.
- **All 11 labelled events, descriptive:** satellite ViT-L − ImageNet per event and its t-interval (10 df,
  97.5%), from the k01 scores. Stated plainly: the satellite model was chosen on 5 of these 11 events, so this
  summary is biased in its favour.

### A5 Masked-building control with a placebo (Dr. Aponso, M4; M. Edirisooriya, Task 3)

- **Setting:** DINOv3 ViT-B/16, native, fp16, development regime and development events, as in p06. ViT-L is not
  run.
- **Conditions,** each re-encoded from the SAR tile:
  1. *masked 1 m*: every footprint of the tile masked (as drawn and, where g01 found a confident offset, also at
     the shifted position), grown by 1 m, filled with the median of the tile's valid unmasked pixels (p06 as
     committed);
  2. *masked 3 m*: the same, grown by 3 m (buffer sensitivity);
  3. *placebo 1 m*: the same pixel mask moved as a whole within the tile (circular shift), so that it covers the
     same number of pixels but away from the buildings. 50 shifts are drawn per tile (seed: the CRC32 of the tile id) and the
     one that overlaps least with the buildings and their 10 m rings is used. The remaining overlap is reported.
- **Pooling:** 10 m ring of each building (and outline, for the placebo only), the same buildings in every
  condition. No-data pixels stay 0.
- **Comparisons** (95%, per event and event-level):
  - unmasked ring − masked ring;
  - placebo ring − masked ring (the key one: building removal beyond equal-area occlusion);
  - outline − masked ring;
  - masked ring − image-free;
  - masked 3 m − masked 1 m;
  - outline − placebo outline (equal-area occlusion away from the building).
- **Reading, fixed now:** if the masked ring stays close to the unmasked and placebo rings, the context evidence
  is strengthened, but shortcut causation is not proven. If it drops below the placebo, ring tokens carried
  building signal, and the paper says so. Masking removes all buildings of the tile together, not only the
  target building; the paper says this too.
- **Pilot:** 20 tiles are timed first. If the three conditions would exceed 2 GPU hours, *masked 3 m* is dropped
  and this is reported.
- **Fallback if not run:** the paper drops "the surroundings alone score as well as the building" and "upper
  bound". The ring result is called spatial-pooling sensitivity, and the shortcut claim rests on the image-free
  control alone.

### A6 Locked regime with saved features: web DINOv3 ViT-L and re-extraction (Dr. Aponso, M3; Task 7a)

- **Notebook k02** (High-RAM runtime). It rebuilds the building table (its counts per event and class must equal
  k01's) and extracts outline features for every labelled event with DINOv3 ViT-L/16 web
  (`facebook/dinov3-vitl16-pretrain-lvd1689m`, fp32, ImageNet statistics, as in p04), satellite ViT-L, ImageNet
  ViT-B and DINOv3 ViT-B. Settings are identical to k01, and the features are saved to Drive this time.
- **Reproduction check, reported before the comparisons:** the re-extracted satellite ViT-L, ImageNet and DINOv3 ViT-B features must
  give per-event AUROCs within 0.005 of k01 on all 11 events. If any is not, the difference is reported and k01's
  numbers stand.
- **Comparisons on the confirmatory events** (97.5%, decision table, post-lock exploratory):
  - satellite ViT-L − web ViT-L;
  - web ViT-L − ImageNet ViT-B.
- **Also,** descriptive: satellite − web ViT-L on all 11 events.
- **Code-path check:** the encoder, pooling and probe code must be identical to the `prereg-freeze` commit
  (`git diff prereg-freeze -- src/damagesar_bench/encoders src/damagesar_bench/pooling src/damagesar_bench/probe`
  is empty, except the docstring fix of E6).

### A7 Geometry plus encoder (Dr. Aponso, M9)

- **Probe input:** the encoder's pooled outline features concatenated with the four image-free geometry
  features, standardised together. Same probe and folds.
- **Settings:** satellite ViT-L, ImageNet ViT-B, DINOv3 ViT-B.
- **Regimes:** development regime (cached features) and locked regime (k02 features).
- **Comparisons:**
  - (encoder + geometry) − geometry alone: what the image adds beyond geometry;
  - (encoder + geometry) − encoder alone.
- Levels as in the common rules.

### A8 Stronger offset null (M. Edirisooriya, Task 4; Dr. Aponso, minor 3)

- **Offsets:** the c07 offset measurement repeated with **99 null tiles** per tile, drawn with seed 0 from the
  same event. Where an event has fewer than 100 other tiles, all of them are used. A tile beats the null when its
  gain exceeds the 95th percentile of its null gains.
- **Reported:**
  - per event, the share of tiles that are clear, the share that beat the null, and the share that do both;
  - the Marshall row explained;
  - overlays for up to three tiles per event, chosen by a fixed rule: the strongest clear tile that beats the
    null, the weakest clear tile, and the median-gain tile.
- **Gate 1 null:** g01's random-shift control repeated with **R = 100** draws (`rshift:0` … `rshift:99`), with
  C2 pooling and outline pooling extracted again in the same run. C2's mean gain is compared with the 95th
  percentile of the 100 null mean gains. Each tile is encoded once and its tokens re-used for every pooling. The
  gate uses AUROC point estimates only, so these bench runs use 200 bootstrap replicates instead of 2,000.
- **Neither result changes the Gate 1 verdict (not passed) or RQ2** (not run).
- **Runtime:** the offset null is timed on 20 tiles of the largest event first; if the full run would exceed
  4 CPU hours, it is not run, the paper calls the original comparison a three-reference heuristic, and drops
  "real offset" and "the outlines already line up". The Gate 1 null runs in 10 groups of draws; the first two
  are timed, and if the whole run would exceed 8 hours it stops, and the paper drops the percentile wording (with
  R = 10 the 95th percentile is in effect the largest draw).

## 5. Order of work

1. Both supervisors approve this plan (recorded in `docs/FREEZE.md`).
2. This file, as a PDF, is uploaded as a new version of Zenodo record 24443763. The supervisor's name in the
   record is corrected to Aponso.
3. `docs/FREEZE.md` gains a Plan v2 section (date, version DOI, approval), and the merge commit is tagged
   `prereg-v2`.
4. The code for A1–A8 (`src/damagesar_bench/planv2/`, notebooks in `notebooks/planv2/`) was written and tested
   on synthetic data before this deposit; no Plan v2 analysis had been run on real data. Each notebook refuses
   to start until step 3 is done. They are run in this order: A4 with the saved-score part of A3; the
   development regime (A2, A3, A7); k02 (A6); the locked regime (A2, A3, A7); A5; the offset null and the Gate 1
   null (A8); the ledger (A1) last, so that it covers every run.
5. The release steps R1–R4 follow; then the manuscript is revised.

**Compute estimate** (Tesla T4; from logged timings):

- A6: about 3.5–4.5 h on a High-RAM runtime. In k01, satellite ViT-L took 5,306 s and ImageNet and DINOv3 ViT-B
  about 13–14 min each, for 2,400 tiles; web ViT-L is assumed to take about as long as satellite ViT-L.
- A5: under 1 h (development and secondary tiles at about 2.9 tiles/s per condition).
- A8 Gate 1 null: several hours, mostly pooling 102 methods and probing 100 settings (stopped above 8 h).
- A1–A4, A7 and the offset null: CPU only; the locked-regime part of A2 and A7 about 1.5–2.5 h on a High-RAM
  runtime.

## 6. Release and reporting (not analyses)

- **R1:** clean r01 run from the `prereg-v2` commit on a fresh runtime, with all development-phase checks
  (including p04, g01, b02, p05); results logged.
- **R2:** the 31 Oct 2026 audit notebook added to the repository and tagged `audit-2026-10-31`, if it can be
  recovered (E3).
- **R3:** GitHub release v1.0.0 archived on Zenodo (code DOI); a results deposit (per-event metrics, comparison
  tables, the fold ledger and, where the event's BRIGHT label licence allows, per-building scores; otherwise a
  join script) with its own DOI. Each event's label licence is checked in the BRIGHT record before deposit.
- **R4:** the paper reports k01 first and unchanged; Plan v2 results are in a separate, labelled section; and the
  development and locked training regimes are stated wherever numbers are compared.

**Out of scope** (named as future work): a new confirmatory test on unseen events; a tuned fine-tuning baseline;
SAR or geospatial foundation models; BRIGHT's optical-plus-SAR models aggregated in footprints; intermediate
layers and per-building crops; log or despeckled SAR input.

## 7. Deviations from this plan

Any change after the `prereg-v2` tag is listed here with its date and reason.

**D1 (16 Dec 2026): refit check.** §4 (A1, A2) said that recomputed ordinary scores must equal the saved ones to
within 10⁻³. The first development-regime run stopped at that check before producing any A2, A3 or A7 result. A
read-only diagnostic in the same session found: the same library versions as k01 (scikit-learn 1.6.1, NumPy 2.4.6,
pandas 2.2.3), the same input file as p03 (identical SHA-256), the same 80,287 buildings and the same training
events and row counts in every fold. Four folds agreed to within 2 × 10⁻⁴. In the Congo fold of DINOv3 ViT-B the
solver stopped after 133 iterations instead of p03's 136, so scores differed by up to 0.024 (mean 0.0013) and the
AUROC by 0.0003 (0.8495 against 0.8492). This is numerical noise in where the lbfgs solver stops on different
hardware, not a change of data. The check is therefore replaced by: every saved building recomputed, the same
training events in every fold, and per-event AUROC within 0.005 (the rule already used for the k02 reproduction
check). The largest score difference is still reported. The change applies to A1 and A2 and was made before any
of their results existed.

**D2 (17 Dec 2026): record of the 31 Oct 2026 audit (E3, R2).** Plan v1 §7, E3, R2 and the first row of
`EXPERIMENT_LOG.md` call the 31 Oct audit "a Colab notebook". The records made at the time say otherwise: the
project note of 31 Oct is headed "computed in-browser from Hugging Face Kullervo/BRIGHT" (zip archives read by
HTTP range requests, TIFF files parsed directly; labels and instance files in full, SAR on 24 tiles per event),
`AI_USE_LOG.md` lists it as a script written and run by the AI assistant, and the proposal of 3 Nov 2026 lists it
among "dataset audits run by AI tools". The audit was therefore run by the AI assistant in a browser session, not
in Colab, and its code was not kept as a file. So R2 cannot be done as written: there is no notebook to add and
the tag `audit-2026-10-31` will not be created. What remains: (i) its outputs, written down on 31 Oct 2026 in the
project notes (the source of the figures in v1 §7 and the paper); (ii) the author's own check on 3 Nov 2026
(B3, B4), which recomputed the class counts from the full data in Colab and reproduced BRIGHT's zero-shot UNet;
that notebook is now in `notebooks/history/` with its outputs. That notebook also printed per-event pixel class
shares for the confirmatory events, the same kind of information v1 §7 already discloses ("class and instance
counts"). A slide-figure script from late October drew BRIGHT label outlines on one SAR tile (default event
Beirut, a development event); whether it was also run on a confirmatory event is not recorded. It computed no
counts or metrics. Nothing in v1 §7's three groups (untouched, partly known, shaped a hypothesis) changes. The
paper describes the audit as above.

**D3 (18 Dec 2026): a within-event diagnostic, post-hoc, not registered.** Recorded here before it was run. After
the Plan v2 runs, the held-out AUROC was below chance for some events (e.g. Beirut in the locked regime, about
0.37 for the DINOv3 models; Marshall destroyed-only, 0.32), and this plan has no analysis that says why. D3 asks
one question: in such an event, is the damage signal in the frozen features *missing*, or *present but pointing
the other way* from the events the probe trained on? It is a diagnostic chosen after seeing those held-out
results, so it is reported as post-hoc and changes no verdict (RQ1, Gate 1, C3, RQ3).
*Method.* For each of the 11 labelled events and the 4 locked encoders (satellite and web DINOv3 ViT-L, DINOv3
ViT-B, ImageNet ViT-B; outline pooling; the k02 features), the same probe as the benchmark (L2 logistic, C = 1,
class-balanced, scaler fit on training rows only) is trained on the event's own buildings in 5-fold
cross-validation with whole tiles kept together (stratified, seed 0). The AUROC of the out-of-fold scores
(within-event) is set beside the held-out AUROC of the same buildings from the saved k02 scores (probes trained on
the other ten events). Two tasks: damaged or destroyed vs intact; destroyed vs intact for events with at least
100 of each (held-out side as A3's destroyed-only AUROC). Both get a 95% tile-cluster bootstrap interval (2,000
draws).
*Reading, fixed now.* Reversed: within-event interval above 0.5 and held-out interval below 0.5. Transfers: both
intervals above 0.5. No within-event signal: within-event interval reaches 0.5 or lies below it. Unclear: within-
event interval above 0.5 and held-out interval containing 0.5.
*Inclusion.* An event-task is left out, with its reason, if any test fold has fewer than 10 positive or 10
negative buildings, or if a probe does not converge.
*What was looked at before recording this.* Only that the k02 feature files exist and, from tile ids and labels,
how many damaged buildings and tiles each event has per fold (every event passes the rule above; Morocco is the
thinnest, about 11 positives per fold). No within-event score had been computed.
*Caveats.* A within-event score uses the target event's labels, so it is not an unseen-event result. Where damage
sits in few tiles (Beirut: 13 of 111 tiles), a probe can partly learn place rather than damage even with tiles
kept together. The bootstrap does not refit the folds. Code: `src/damagesar_bench/planv2/within_event.py` (tests
in `tests/test_planv2_within_event.py`); notebook `notebooks/planv2/d3_within_event.ipynb`, which refuses to run
unless this paragraph is in the plan.

**D3a (18 Dec 2026): D3 rerun with balanced tile folds.** Recorded here before its run. *What happened.* D3 ran on
18 Dec 2026 (finished 03:14 Sri Lanka time; run folder `2026-12-17_d3-within-event`, Colab's UTC date; commit
41144a6): 88 rows, 56 included. Besides the 12 rows left out as expected by the destroyed-count rule (Beirut,
Haiti, Morocco, destroyed task), 20 rows were left out by the 10-per-fold rule: the damaged task of Beirut (a test
fold with 0 positives), Congo (3) and Morocco (6), and the destroyed task of Bata (0) and Libya (5), for each of the
4 encoders. *Correction to D3.* D3 says every event passes the 10-per-fold rule. That was wrong: the check was done
with scikit-learn 1.9, the run used Colab's 1.6.1, and `StratifiedGroupKFold` assigns tiles to folds differently
in the two versions. The left-out rows reflect that assignment, not too few damaged buildings (Beirut has 653).
*What was seen before writing this.* The readings of the 56 included rows; the 32 left-out rows have no result.
*D3a.* All 88 rows are run again with one change: tiles are assigned to folds by a fixed rule with no random
numbers and no library (`balanced_tile_folds`): tiles in order of most damaged buildings, each tile with damage to
the fold with the fewest damaged buildings so far, each tile without damage to the fold with the fewest intact
buildings so far. Everything else is as in D3 (probe, tasks, 10-per-fold and destroyed-count rules, 95% tile
bootstrap, the four readings, the caveats). *Fixed now, before the run:* (1) the D3a table is the reported table
for all 88 rows, whatever it shows; (2) the D3 table stays on record unchanged and is reported beside it in the log
and an appendix; (3) the number of rows whose inclusion or reading differs between D3 and D3a is reported, as a
check on how much the fold split matters. *Checked before recording this* (from tile ids and labels only, with the
D3a rule, which gives the same folds in any library version and row order): on the damaged task every event
passes (fewest damaged buildings in a test fold: Morocco 11, Haiti 25, Bata 72, Marshall 115, Beirut 127; fewest
intact: Hawaii 183). The destroyed task was not checked beforehand (it needs each building's class); the rule
applies in the run. D3a changes no verdict (RQ1, Gate 1, C3, RQ3). Code: `within_event.py`
(`fold_rule="balanced_tiles"`); notebook `notebooks/planv2/d3a_within_event.ipynb`, which refuses to run unless
this paragraph is in the plan.
