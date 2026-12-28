# Plan v2 addendum notebooks (A9-A11)

All results are **post-lock exploratory (Plan v2 addendum)**, fixed in `docs/preregistration_v2_addendum.md`
(DOI 10.5281/zenodo.25726156). Every notebook refuses to start unless the addendum is deposited and tagged
(`prereg-v2-addendum`, `src/damagesar_bench/addendum/guard.py`). k01 is never rerun.

Run order (CPU runtime; High-RAM for A10 and A9; secret `GH_TOKEN`):

| Order | Notebook | What | Time |
|---|---|---|---|
| 1 | `a11_average_precision.ipynb` | A11: AP and prevalence from the saved k01/k02 fold scores (no fits) | 10-20 min |
| 2 | `a10_texture_locked.ipynb` | A10: b02 texture + random forest, locked regime, all 11 events | 1-1.5 h |
| 3 | `a9_label_budget.ipynb` with `STAGE = 1` | warm-start check, timing run, image-free ceiling, then the development events and Marshall | set by the timing run |
| 4 | `a9_label_budget.ipynb` with `STAGE = 2` | the 5 confirmatory events from the **same commit** (checked), then the readings | set by the timing run |

Do not change the code between steps 3 and 4. After a disconnect, set `RESUME_RUN` to the earlier run folder
and run all cells again with the same `STAGE`; finished (feature set, event) pairs are skipped.

The code is in `src/damagesar_bench/addendum/` and is tested on synthetic data in `tests/test_addendum.py`.
