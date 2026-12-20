# DamageSAR-Bench

A reproducible, leakage-audited toolkit for **building-level damage classification from SAR on unseen disasters**.

Building footprints are given; the toolkit classifies each one as damaged or intact from post-event SAR, testing frozen general-purpose vision encoders on disasters they have never seen (leave-one-event-out on the [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT) dataset). It adds image-free and neighbourhood (ring) controls at building level, and two candidate methods tested under gates fixed in advance: **image-matched footprint pooling** (C2), which moves outlines to where the SAR signal is measured, and **label-free recalibration** (C3), which estimates a new event's damage rate without labels. Neither method passed its gate; both are reported as negative results.

Final-year project, 6SENG010C Software Engineering Final Project (2026–27), Thinuka Lehan, Informatics Institute of Technology (IIT), Colombo. Supervised by Maninda Edirisooriya (IIT) and Achala Aponso (Curtin University).

**Paper:** T. Lehan, M. Edirisooriya and A. Aponso, *DamageSAR-Bench: A Pre-Registered, Building-Level Benchmark of Frozen General-Purpose Vision Encoders for SAR Damage Classification on Unseen Disasters*, prepared for IEEE Access (sources in [`paper/ieee-access/`](paper/ieee-access/)).

## Archived records (Zenodo)

| What | DOI |
|---|---|
| Code release v1.0.0 (this repository) | [10.5281/zenodo.25444370](https://doi.org/10.5281/zenodo.25444370) (all versions: [10.5281/zenodo.25444369](https://doi.org/10.5281/zenodo.25444369)) |
| Results archive v1.0.0 (per-building scores, metrics, tables; no BRIGHT labels) | [10.5281/zenodo.25445732](https://doi.org/10.5281/zenodo.25445732) |
| Analysis plan v1, frozen 22 Nov 2026 | [10.5281/zenodo.24443763](https://doi.org/10.5281/zenodo.24443763) |
| Analysis plan v2 (registered amendment), 16 Dec 2026 | [10.5281/zenodo.25252309](https://doi.org/10.5281/zenodo.25252309) |

## Project state (20 Dec 2026)

- **Analysis plan frozen on 22 Nov 2026** and deposited on Zenodo; git tag `prereg-freeze` (commit `92fba68`); freeze record in [`docs/FREEZE.md`](docs/FREEZE.md).
- **Development-phase experiments** (benchmark, controls, five encoders, Gate 1, recalibration, fine-tuned and texture references, confound controls) were run on the development events; every run and its result is recorded in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).
- **Locked confirmatory test (k01)** was run once at the frozen commit on 22–23 Nov 2026. A first run stopped for lack of memory before any result was written; it was rerun unchanged on a High-RAM runtime. RQ1 (satellite-pretrained DINOv3 ViT-L minus ImageNet ViT-B, five confirmatory events): −0.001 AUROC, 97.5% interval [−0.147, +0.145], **inconclusive**. Details: [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) and [`paper/locked_results/`](paper/locked_results/), checked against the frozen decision table by `paper/tools/fill_locked.py`.
- **Plan v2** ([`docs/preregistration_v2.md`](docs/preregistration_v2.md)) was registered on 16 Dec 2026 as a new version of the same Zenodo deposit, git tag `prereg-v2`, before any of its analyses ran. It corrects six errors found after the freeze (E1–E6), records deviations D1–D3a, and fixes the post-lock exploratory analyses A1–A8 and the clean reproduction R1, all run on 16–18 Dec 2026 (notebooks in [`notebooks/planv2/`](notebooks/planv2/)). k01 and the RQ1 verdict do not change.

> **Decision support only.** Not validated for operational rescue decisions.

## Status

| Command | What it does | Status |
|---|---|---|
| `bench validate` | Checks data: pairing, shape, CRS, geotransform, label values, no-data | ✅ |
| `bench audit` | Writes `splits.json` (leave-one-event-out folds); the confirmatory-label lock itself is enforced at every hand-over (`contracts.py`) | ✅ |
| `bench status` | Shows event roles and whether confirmatory labels are locked | ✅ |
| `bench buildings` | Builds `buildings.parquet` from BRIGHT instance labels (footprints, ground area, no-data rule, labels where unlocked) | ✅ |
| `bench extract` | Encodes tiles and pools building features (outline, dilated, 10 m ring); resumable per tile. Image-matched pooling (C2) needs per-tile shifts and runs from Python (`c2_offsets.py`, g01 notebook) | ✅ |
| `bench run` | Probes, per-event metrics, comparisons with event-level verdicts; the image-free control runs as a features file | ✅ |
| Python API / notebooks | Label-free recalibration (C3, `recal/`, nested version in `planv2/`), locked analysis (`locked.py`), references (`baselines/`), masked-building control (`controls/masked.py`), Plan v2 analyses (`planv2/`), results archive (`release/`) | ✅ |
| `bench report` | Markdown report from a run folder | ✅ Markdown · ⏳ HTML report and model card |
| `bench new-event` | Damaged-building estimate for an unlabelled event | ⛔ not built: label-free recalibration (C3) did not pass its gate, also in its nested form, so the claim was withdrawn |

## Install

```bash
git clone https://github.com/ThinukaLehan/damagesar-bench.git
cd damagesar-bench
pip install -e ".[dev]"      # core + tests
pip install -e ".[ml]"       # encoders (PyTorch, Transformers)
```

On Colab or Kaggle, do **not** use `pip install -U`; install with `pip install -e .` only.

## Quick start (Colab)

```bash
# BRIGHT downloaded and unzipped to /content/bright/{post-event,target}
bench status
bench validate --root /content/bright --out /content/drive/MyDrive/DamageSAR-Bench/04_outputs/runs/<date>_validate
bench audit --out /content/drive/MyDrive/DamageSAR-Bench/01_data/derived
```

## Reproducing the paper

The development-phase numbers of the paper (all except those of the fine-tuned reference, whose GPU training is not bit-exact) are listed in `paper/expected_values.yaml`; `notebooks/reproduce/r01_reproduce_paper.ipynb` rebuilds them from the public data in a fresh Colab session and prints PASS/FAIL for each. Its clean rerun from the `prereg-v2` tag in a fresh session (17 Dec 2026, about 4.3 hours on a T4) passed all 283 checks, including the ViT-L encoders, texture reference, Gate 1 and confound controls. The locked-test numbers come from the k01 run folder and are checked by `paper/tools/fill_locked.py`; the Plan v2 numbers come from the run folders of `notebooks/planv2/`. The results archive on Zenodo holds all these run folders without BRIGHT's labels; `notebooks/release/z01_results_archive.ipynb` builds it, and its `join_labels.py` joins the scores to labels downloaded from BRIGHT. See [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Pre-registration guard

Event roles live in [`configs/events.yaml`](configs/events.yaml): **5 confirmatory** (Haiti, Türkiye, Morocco, Noto, Bata), **5 development** (Beirut, La Palma, Hawaii, Congo, Libya) and **4 secondary** (Marshall, Mexico, Myanmar, Ukraine) events. Ukraine moved from confirmatory to secondary on 22 Nov 2026 under the plan's own rule (no instance labels, and no open footprint source passed the agreement test). From 9 Nov 2026 until the plan freeze on **22 Nov 2026**, the code refused to read labels of confirmatory events, and probes trained on development and secondary events only; the locked test (k01) refuses to start unless the freeze record, git tag and DOI are in place. The planned freeze date was 10 Jan 2027; it was brought forward with the supervisor's agreement. See [`docs/preregistration.md`](docs/preregistration.md) and [`docs/FREEZE.md`](docs/FREEZE.md).

## Layout

```
configs/            events.yaml (roles, freeze date) · bench.yaml (paths, no-data rule)
src/damagesar_bench/
  data/             discovery, validation, no-data rule, roles + guard, splits   (FR1–FR4)
  encoders/         frozen-encoder plugins                                        (FR5)
  pooling/          outline · dilated · 10 m ring · image-matched (C2)            (FR6)
  probe/            per-fold logistic probes                                      (FR7)
  recal/            EM / BBSE recalibration + abstain rule (C3)                   (FR8)
  controls/         image-free control · masked-building control                  (FR9)
  baselines/        fine-tuned ViT-B and texture + random-forest references
  stats/            metrics, bootstrap, DeLong, sign-flip, t-interval, Hartung-Knapp (FR10)
  report/           (planned) HTML report + model card                            (FR11)
  planv2/           Plan v2 analyses: fold ledger, nested C3, decision metrics, offsets null, within-event diagnostic
  release/          results archive builder (label columns removed and checked)
  freeze.py         freeze check used by the locked test
  locked.py         the locked confirmatory analysis (k01), rehearsed in k00
  drive.py          Google Drive folder layout and per-run output folders
tests/              pytest suite (runs on CPU in CI)
notebooks/checks/   data checks (c01–c07) and the locked-analysis rehearsal (k00)
notebooks/pipeline/ experiment runners (p01–p06, g01, c301, b01, b02)
notebooks/locked/   the locked confirmatory test (k01)
notebooks/reproduce/ r01, rebuilds the paper's development-phase numbers
notebooks/planv2/   Plan v2 analyses (A1–A8, D3, D3a) and the locked re-extraction (k02)
notebooks/release/  z01, builds the results archive for Zenodo
paper/              paper sources (IEEE Access, main; the earlier JSTARS version is kept for its history), claims ledger, expected values, locked results, tools
docs/               pre-registration, freeze record, reproduction guide, ADRs, Google Drive layout
```

## Development

```bash
pytest --cov=damagesar_bench
```

Every change is logged in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md); AI assistance and how it was verified is logged in [`AI_USE_LOG.md`](AI_USE_LOG.md); design decisions are recorded as ADRs in [`docs/adr/`](docs/adr/).

## AI assistance

Parts of the code, tests, documentation and paper text were drafted with Claude (Anthropic), a generative-AI tool, and were reviewed, tested and verified by the author, who is responsible for all content. AI use was approved by the project supervisors. Every use, and how it was checked, is recorded in [`AI_USE_LOG.md`](AI_USE_LOG.md).

## Citation

If you use this toolkit, please cite the code release (doi: [10.5281/zenodo.25444370](https://doi.org/10.5281/zenodo.25444370)); [`CITATION.cff`](CITATION.cff) gives the details.

## Data and licences

BRIGHT SAR imagery is CC BY 4.0 (Capella, Umbra). BRIGHT's labels follow the licence of each event's optical image: CC BY-NC 4.0 for the Maxar events, CC BY 4.0 for La Palma (IGN), and none stated for Hawaii (NOAA). **No BRIGHT data is stored in or redistributed from this repository.** Code: MIT. Results archive: CC BY-NC 4.0.
