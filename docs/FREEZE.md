# Freeze record

The analysis plan (docs/preregistration.md) is frozen. The locked-test notebook (k01) refuses to run unless the
fields below, the git tag and freeze_date in configs/events.yaml agree.

date: 2026-11-22
tag: prereg-freeze
doi: 10.5281/zenodo.24443763
level: 0.975
rq1_encoder: dinov3_vitl16_sat

## Deposit

- Zenodo record: https://zenodo.org/records/24443763 (version 1.0, CC BY 4.0, published 22 Nov 2026)
- File: DamageSAR-Bench_preregistration_2026-11-22.pdf, 87,009 bytes, md5 9a6e7a2beeaa84ac908874e69b9e5a79

## Supervisor agreement

- The ten decisions in the plan's decision record were agreed with Dr. Achala Aponsu by phone on 22 Nov 2026.
- Dr. Aponsu approved depositing the plan and proceeding to the locked test by phone on 22 Nov 2026, at about
  22:15 (Asia/Colombo).

## Order of events

1. Plan deposited on Zenodo (DOI above), 22 Nov 2026.
2. This record merged and the merge commit tagged prereg-freeze.
3. Locked test (k01) run once from a commit that contains the tag.

# Plan v2 record (amendment)

Plan v2 (`docs/preregistration_v2.md`) adds post-lock exploratory analyses; it does not change v1 or the locked test.
The Plan v2 notebooks (`notebooks/planv2/`) refuse to run unless the fields below and the tag agree
(`src/damagesar_bench/planv2/guard.py`).

v2_date: 2026-12-16
v2_tag: prereg-v2
v2_doi: 10.5281/zenodo.25252309

## Deposit

- Zenodo record: https://zenodo.org/records/25252309 (version 2.0 of the same record as v1, CC BY 4.0, published
  16 Dec 2026; the concept DOI 10.5281/zenodo.24443762 covers both versions)
- File: DamageSAR-Bench_preregistration_v2.pdf, 82,420 bytes, md5 d19e5f8d0a9cdcd71ce1d46ec1992a9c
- The supervisor's surname is spelled Aponso (v1 above spells it Aponsu; corrected in the Zenodo metadata of v2).

## Supervisor agreement

- Dr. Achala Aponso and Maninda Edirisooriya approved Plan v2 in a call on 16 Dec 2026, after reading the plan
  (the version deposited on Zenodo) and the response plan to their reviews.

## Order of events

1. Plan v2 merged into main (PR #57) and deposited on Zenodo (DOI above), 16 Dec 2026.
2. This record merged and the merge commit tagged prereg-v2.
3. The Plan v2 code merged; the Plan v2 notebooks run only from commits that contain the tag.

# Plan v2 addendum record (A9-A11)

The Plan v2 addendum (`docs/preregistration_v2_addendum.md`) adds three post-lock exploratory analyses (A9 label
budget, A10 texture reference on the locked events, A11 average precision). It does not change v1, Plan v2 or the
locked test. The addendum notebooks refuse to run unless the fields below and the tag agree.

addendum_date: 2026-12-28
addendum_tag: prereg-v2-addendum
addendum_doi: 10.5281/zenodo.25726156

## Deposit

- Zenodo record: https://zenodo.org/records/25726156 (version 2.1 of the same record as v1 and v2, CC BY 4.0,
  published 28 Dec 2026 (UTC; 29 Dec, 00:02 in Sri Lanka); the concept DOI 10.5281/zenodo.24443762 covers all versions)
- File: DamageSAR-Bench_preregistration_v2_addendum.pdf, 45,488 bytes, md5 4528d0bd49c7bfb14f2f216d6f793680
  (built with pandoc from the addendum as merged in PR #88, commit 14af8fa)

## Supervisor agreement

- Dr. Achala Aponso and Maninda Edirisooriya approved the addendum by phone on 28 Dec 2026, after reading it.

## Order of events

1. Addendum merged into main (PR #88), 28 Dec 2026.
2. Addendum deposited on Zenodo (DOI above), 28 Dec 2026. No A9-A11 analysis had been run.
3. This record merged and the merge commit tagged prereg-v2-addendum.
4. The addendum code merged; the addendum notebooks run only from commits that contain the tag.
