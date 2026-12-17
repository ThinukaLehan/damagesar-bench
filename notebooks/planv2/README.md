# Plan v2 notebooks (post-lock exploratory)

These notebooks run the analyses fixed in `docs/preregistration_v2.md`. Each one refuses to start until Plan v2 is
deposited and tagged (`docs/FREEZE.md` has `v2_date`, `v2_tag`, `v2_doi`, and the `prereg-v2` tag is in the commit's
history). Nothing here re-tests RQ1 or changes the locked test (k01). Open each one in Colab with the FYP Google
account and use **Run all**.

| Order | Notebook | Plan v2 | Runtime | About |
|---|---|---|---|---|
| 1 | `a4_a3_locked_saved_outputs` | A4, A3 (saved scores) | CPU | 5–10 min |
| 2 | `a2_a3_a7_development_regime` | A2, A3, A7 (development) | CPU, High-RAM | 30–60 min |
| 3 | `k02_locked_features_web_vitl` | A6 | T4 GPU, High-RAM | 3.5–4.5 h (resumes after a crash) |
| 4 | `a2_a3_a7_locked_regime` | A2, A3, A7 (locked) | CPU, High-RAM | 1.5–2.5 h |
| 5 | `a5_masked_placebo_control` | A5 | T4 GPU | 30–60 min |
| 6 | `a8_offset_null` | A8 (offsets) | CPU | 30–90 min |
| 7 | `a8_gate1_null_r100` | A8 (Gate 1 null) | T4 GPU, High-RAM | several hours (stops above 8 h) |
| 8 | `a1_fold_ledger` | A1 | CPU | 20–40 min; run last |
| 9 | `d3_within_event` | D3 (deviation, post-hoc diagnostic) | CPU, High-RAM | 1–2.5 h; after D3 is merged |
| 10 | `d3a_within_event` | D3a (D3 rerun with balanced tile folds; reported table) | CPU, High-RAM | 1.5–2.5 h; after D3a is merged |

Secrets: `GH_TOKEN` for all; `HF_TOKEN` for the GPU notebooks. Every notebook writes into its own run folder in
`04_outputs/runs/` and files a copy of itself in `03_notebooks/planv2/`. The code they call is in
`src/damagesar_bench/planv2/` (tested in `tests/test_planv2_*.py`).
