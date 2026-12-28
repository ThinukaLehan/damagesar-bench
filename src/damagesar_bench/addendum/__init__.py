"""Plan v2 addendum (``docs/preregistration_v2_addendum.md``): post-lock exploratory analyses A9-A11.

Every result made with this package is **post-lock exploratory (Plan v2 addendum)**. Nothing here re-tests RQ1 or
changes the locked test (k01). The notebooks in ``notebooks/addendum/`` refuse to start unless the addendum is
deposited and tagged (``guard.check_addendum``).

Modules:

* ``guard``         the addendum record in ``docs/FREEZE.md`` and the ``prereg-v2-addendum`` tag check;
* ``label_budget``  A9: probes with k labelled tiles of the target event (S0, S1, S2) and the fixed readings;
* ``texture_locked`` A10: the b02 texture + random forest reference in the locked regime;
* ``average_precision`` A11: average precision with tile-cluster intervals from saved fold scores.
"""

POST_LOCK = "post-lock exploratory (Plan v2 addendum)"
