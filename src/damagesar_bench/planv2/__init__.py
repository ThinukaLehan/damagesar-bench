"""Plan v2 (``docs/preregistration_v2.md``): post-lock exploratory analyses A1-A8.

Every result made with this package is **post-lock exploratory**. Nothing here re-tests RQ1 or changes the locked
test (k01). The notebooks in ``notebooks/planv2/`` refuse to start unless Plan v2 is deposited and tagged
(``guard.check_plan_v2``).

Modules:

* ``guard``      the Plan v2 record in ``docs/FREEZE.md`` and the ``prereg-v2`` tag check;
* ``ledger``     A1: fold and provenance ledger and its automated assertions;
* ``nested_c3``  A2: nested label-free recalibration (corrects E1), soft BBSE, source-chosen threshold;
* ``decision``   A3: decision metrics from saved scores, reliability bins, destroyed-only AUROC;
* ``locked_tables`` A4: tables and summaries from the saved k01 outputs;
* ``combine``    A7: encoder features joined with the image-free geometry features;
* ``offsets_null`` A8: the footprint-to-SAR offset with a 99-tile permutation null;
* ``token_cache`` A8: re-use one encoding pass for many pooling methods (Gate 1 null with R = 100).

The placebo mask of A5 is in ``controls/masked.py``.
"""

POST_LOCK = "post-lock exploratory (Plan v2)"
