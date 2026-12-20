# DamageSAR-Bench · TODO

Single tracking list for the project. Tick a box (`- [x]`) when done and add the date.
**Owner:** **You** = Thinuka · **Claude** = AI assistant (code/docs; logged in `AI_USE_LOG.md`) · **Sup** = Dr. Achala Aponso, Maninda Edirisooriya.
**Key dates:** plan freeze **10 Jan 2027** · Gate 1 note **18 Dec 2026** · IPD submission **28 Jan 2027** (aim earlier).
**Rules:** every change goes through a branch + pull request that you merge (never push to `main`); Claude pushes the branch and gives the compare link, title and description, and **you** open the PR (from 16 Dec 2026) · all runs in the FYP Google account (`?authuser=1`, check the email) · Drive under `MyDrive/DamageSAR-Bench/` only · no AI co-author lines in commits · no confirmatory labels before 10 Jan.

Last updated: 17 Dec 2026 (section 0: Plan v2 registered and run; older sections unchanged)

---

## 0 · Plan v2 and journal revision (added 15 Dec 2026)

Response plan (both reviews): spreadsheet "DamageSAR-Bench: response plan". Plan: `docs/preregistration_v2.md` (PR #57).

- [x] Read Plan v2 and send it to both supervisors for approval — **You** (16 Dec)
- [x] Approve Plan v2 — **Sup** (Dr. Achala Aponso, Maninda Edirisooriya; call, 16 Dec)
- [x] Zenodo: "New version" of record 24443763, upload the Plan v2 PDF, correct "Aponsu" to "Aponso" — **You** (16 Dec; DOI 10.5281/zenodo.25252309)
- [x] Add the Plan v2 DOI and approval to `docs/FREEZE.md`; merge the plan; tag `prereg-v2` — **Claude** then **You** (16 Dec; PRs #57, #59; tag on 8de6004)
- [x] Implement and test A1–A8; notebooks refuse to run without `prereg-v2` — **Claude** (16 Dec; PR #58; deviation D1 in PR #60)
- [x] Run A4 and the saved-score parts of A3 (CPU), then k02 (A6, High-RAM T4, ~3.5 h), A5 (p06 + placebo), A2, A7, A8 — **You** (16–17 Dec; checked, see `EXPERIMENT_LOG.md`)
- [x] Run A1 (fold ledger) last — **You** (17 Dec; all assertions passed)
- [x] Tell both supervisors about deviation D1 (refit check) and send a short summary of the Plan v2 results — **You** (17 Dec; framing approved)
- [x] D3 within-event diagnostic: merged (PR #64), supervisors told, run 18 Dec (56 of 88 rows; Beirut left out by the fold check) — **You**
- [x] D3a: merged (PR #65), supervisors told, run 18 Dec (76 of 88 rows; 54 of 56 readings unchanged from D3) — **You**
- [x] Find the 31 Oct audit notebook — **You** (17 Dec: it was run by the AI assistant in a browser, not in Colab, so there is no notebook; recorded as Plan v2 D2. The 3 Nov check notebook was found and added to `notebooks/history/`)
- [x] Clean r01 rerun from the `prereg-v2` commit — **You** (17 Dec; 283 of 283 checks passed)
- [x] GitHub release v1.0.0 → code DOI 10.5281/zenodo.25444370 (all versions: 10.5281/zenodo.25444369) — **You** + **Claude** (20 Dec)
- [x] BRIGHT licence check (20 Dec): Maxar CC BY-NC 4.0, La Palma CC BY 4.0, Hawaii NOAA (none stated), SAR CC BY 4.0 — **Claude**
- [x] Results record drafted on Zenodo, DOI reserved 10.5281/zenodo.25445732 (CC BY-NC 4.0) — **Claude** (20 Dec)
- [ ] Run `notebooks/release/z01_results_archive.ipynb` in Colab, upload the zip to the Zenodo draft, publish — **You**
- [ ] Revise the manuscript (IEEE Access template, wording fixes, Plan v2 section, bios and photos) — **Claude**
- [ ] Full paper to both supervisors (target 28 Dec 2026); submit to IEEE Access (target about 4 Jan 2027) — **You**
- [x] IEEE Access template build, style pass, Datasets and Code section, tools-use statement, Dr. Aponso's bio and Curtin affiliation — **Claude** (19–20 Dec)
- [x] Maninda's IIT e-mail (maninda.e@iit.ac.lk, added 20 Dec)
- [x] Dr. Aponso's photo: taken from his IEEE Access biography (paper 11575575), 212 × 277 px, as he asked (20 Dec)
- [ ] Collaboration author for the APC (checklist item 5; e.g. Lakshika Chandradeva): decide with both supervisors. IEEE requires every author to meet its authorship definition, and only one corresponding author can be named at submission — **Sup** + **You**
- [ ] Reference check: import `paper/jstars/refs.bib` into Zotero and run refassist (https://refassist.ieee.org/); send any flags to Claude — **You**
- [ ] Final checks before submission: Paperpal preflight, IEEE PDF eXpress, plagiarism check, cover letter, graphical and video abstract, portal keywords (3–10), ORCID linked, high-resolution figures kept — **You** + **Claude**

## 1 · Right now (blocked on you)

- [x] Create a fine-grained GitHub token (read-only Contents, damagesar-bench only) — **You** (10 Nov)
- [x] Add `GH_TOKEN` to Colab Secrets in the FYP account — **You** (10 Nov)
- [x] Add `HF_TOKEN` (Hugging Face → Settings → Access Tokens → Read) to Colab Secrets — **You** (14 Nov)
- [x] Run **c06_sar_scene_metadata** — first run 10 Nov (rerun after the c06 fix PR)
- [x] Run **c04_dinov3_forward_pass** (T4) — check 8 PASS (14 Nov)
- [x] Run **c01_data_validation** — checks 1–4 PASS (14 Nov)
- [x] Run **p01_building_table** — 244,976 buildings; ADR 0001 round 2 (14 Nov)
- [x] Copy the 3 Nov files from the old account into `DamageSAR-Bench/01_data/derived/` (14 Nov)
- [x] Share the 3 Nov UNet notebook so c05 can be written (checks 9–10) — **You** (17 Dec; in `notebooks/history/`)
- [ ] OK to delete the old "Untitled1" scratch notebook in the other account? — **You** decide

- [x] Merge PRs #1–#8 (all in `main`, 13 Nov)
- [ ] Delete the old branches on GitHub (all their work is in `main`) — **You**, or tell Claude
- [x] Run **p02_resolution_benchmark_v0** (T4) — features done 20 Nov; bench run crashed (out of memory), rerun as **p02b** on CPU after PR #11
- [ ] Run **p03_controls_and_imagenet_v0** (T4, ~45 min): image-free + ring controls (RQ4) and ImageNet ViT-B baseline (RQ1 preview) — **You** (after its PR)
- [x] C2 feasibility note (`docs/c2/feasibility_2026-11-20.md`, 20 Nov): Hawaii and La Palma have no measurable offset → Gate 1 rule to settle before any C2 AUROC — **Claude**
- [ ] Decide the Gate 1 rule (keep / offset events only / image-matched shift) — **Sup**
- [x] Per-tile footprint-vs-SAR offset code + c07 notebook (21 Nov) — **Claude**
- [x] Run **c07_c2_offsets** (CPU) — 22 Nov; results in `docs/c2/feasibility_2026-11-20.md`
- [ ] Rerun **c06** after the c06-fix PR — **You**
- [x] ~~Add the 31 Oct audit notebook to the repo so it can be tagged `audit-2026-10-31`~~ — not possible (Plan v2 D2, 17 Dec 2026)

## 2 · Supervisor call (briefing: https://claude.ai/artifact/KAf19x9q4LR5S9bHe4jZaT)

- [ ] Arrange the call and share the briefing doc — **You**
- [ ] D1 Multiplicity: Bonferroni, 97.5% per primary claim — **Sup**
- [ ] D2 Probes train on dev + secondary only before 10 Jan (needed by **24 Nov**) — **Sup**
- [ ] D3 Ukraine agreement test on dev events (needed by **23 Nov**; instance labels do not cover Ukraine) — **Sup**
- [ ] D4 DINOv3 on Ukraine: aggregate-only, or move Ukraine to secondary — **Sup**
- [ ] D5 Gate 2 redefined and moved to ~25 Jan (inside the IPD) — **Sup**
- [ ] Presentation slot date — **Sup**
- [ ] Paper: authorship (supervisor co-author?); is a preprint/submission allowed before the FYP report is marked?; venue AI-use rules; time budget — **Sup** (see `paper/PAPER_PLAN.md`)
- [ ] Questions 6–10 added to the briefing (14 Nov): pooling resolution, C2 main route (image matching), Gate 1 null, C3 pass rule, paper — **Sup**
- [ ] Record outcomes in the briefing's Outcome table + `FYP_Master` — **Claude** (after you report)

## 3 · Results to process after runs (Claude)

- [ ] c06 → fix the coverage label, add the Umbra per-event folder search, rerun, copy the CSV into `docs/c2/` (first run logged 14 Nov)
- [x] p01 → label format OK, raster agreement ≈ 100%, ADR 0001 round 2 written (14 Nov); area check fixed (BRIGHT `area` = bounding box)
- [x] ADR 0001 round 3 (p02 + p02b, 20 Nov) → native resolution
- [x] c01 → all per-event tile counts match 3 Nov; checks 1–4 marked (14 Nov)
- [x] c04 → check 8 marked; timing 10.5 tiles/s (14 Nov)
- [ ] Write c05 UNet reproduction notebook (after you share the 3 Nov notebook)
- [x] Building label source: instance JSON; agreement with the label raster ≈ 100% (14 Nov)

## 4 · Week 1–2 (9–23 Nov)

- [x] Repo + CI + logs (9 Nov)
- [x] Drive layout (9 Nov)
- [x] Reproduce checks 5–7 in FYP account (9 Nov)
- [x] Building table code + 58 tests (9 Nov)
- [x] C2 matcher + c06 notebook (9 Nov, commit 919b7de)
- [ ] `c2_metadata_by_event` results (first run 10 Nov; final after the c06 fix)
- [x] ADR 0001 round 2 (14 Nov)
- [ ] B5 timing (DINOv3 1024 px fp16)
- [ ] Pre-registration skeleton filled in (`docs/preregistration.md`)
- [ ] Ukraine unit decision path (after D3/D4)
- [ ] Tag the 31 Oct audit commit — **Claude**
- [ ] Fix repo description typos ("building-lvel", "disastes") — **You** on GitHub (or Claude via browser)

## 5 · 24 Nov – 18 Dec (towards Gate 1)

- [x] Encoder plug-in interface + ImageNet ViT-B, DINOv2, DINOv3 wrappers (10 Nov, PR #4; real-weights check in c04) · SAR encoder still to add
- [x] `bench extract`, resumable per tile (10 Nov, PR #4)
- [x] Outline / dilated pooling, area-weighted (10 Nov, PR #3)
- [x] Probes + event-held-out folds + event metrics + comparison (10 Nov, PR #2)
- [x] `bench run` (features → probes → metrics → verdicts in one command) and `bench report` v0 (10 Nov, PR #6)
- [ ] Pilot SD → physical check of the MDE
- [ ] Projected (layover-aware) pooling for C2 — uses c06 results
- [ ] Random-shift null
- [ ] Benchmark v0 running by **7 Dec** (else move Gate 1 to 9 Jan, not the freeze)
- [ ] **Gate 1 note — 18 Dec**

## 6 · 19 Dec – 10 Jan (towards the freeze)

- [x] Statistics engine, test-first: metrics, DeLong, cluster bootstrap, t-interval, v11.1 decision table, sign-flip, Hartung–Knapp, exact MDE, pilot-SD rule, Gate 1 (9 Nov, moved up from Dec)
- [ ] Agree the Gate 1 random-shift null rule (proposed in `docs/preregistration.md` §6) — **Sup**
- [ ] Define the C3 pass rule precisely ("better than training-event rate": per event or on average?) — **You/Sup**
- [ ] Controls
- [ ] C3 + stress tests + abstain thresholds
- [ ] New-event dry run (`bench new-event`)
- [ ] Final pre-registration
- [ ] **Freeze + git tag — 10 Jan**

## 7 · 11 – 28 Jan (locked run + IPD)

- [ ] Locked confirmatory run (once)
- [ ] New-event mode on dev events
- [ ] **Gate 2 ~25 Jan** (if D5 agreed)
- [ ] IPD document written and checked
- [ ] **IPD submission — 28 Jan** (aim earlier)

## Cut order if behind

FR13 browser → FR14 decoder → SAR encoder → neighbourhood swap → Ukraine to secondary → simpler abstain checks.

## Housekeeping

- [x] Data contracts between stages + PR template (10 Nov, PR #1)
- [ ] Rename the old Drive run folders to the `cNN_` names — **Claude** (via notebook)
- [ ] Add one line to `paper/CLAIMS_LEDGER.md` whenever a result lands — **Claude**
- [ ] Keep `AI_USE_LOG.md` up to date with each AI-assisted change — **Claude**/**You**
