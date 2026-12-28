"""A11 (Plan v2 addendum): average precision for the locked tables, from saved fold scores. No new fits.

For every (encoder, pooling, event) in the saved k01/k02 fold scores: AP, the event's prevalence (the AP of a
random ranking), AUROC for reference, and a 95% tile-cluster bootstrap interval of the AP (2,000 replicates,
seed 0; replicates with one class are skipped and counted, as for AUROC). Reported beside AUROC; no verdict
depends on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..stats.bootstrap import _cluster_bootstrap
from ..stats.metrics import auroc, average_precision
from . import POST_LOCK

N_BOOT = 2000
LEVEL = 0.95
SEED = 0


def ap_table(scores: pd.DataFrame, *, n_boot: int = N_BOOT, level: float = LEVEL, seed: int = SEED) -> pd.DataFrame:
    rows = []
    for (enc, pool, ev), g in scores.groupby(["encoder", "pooling", "event"], sort=True):
        g = g[g["damaged"].notna()]
        if g.empty:
            continue
        y = g["damaged"].astype(int).to_numpy()
        s = g["score"].to_numpy(float)
        est = average_precision(y, s)
        b = _cluster_bootstrap(lambda i: average_precision(y[i], s[i]), len(y), g["tile_id"].to_numpy(),
                               n_boot=n_boot, level=level, seed=seed, max_skip_frac=0.05, estimate=est)
        rows.append({"encoder": enc, "pooling": pool, "event": ev, "role": g["role"].iloc[0], "n": len(y),
                     "n_damaged": int(y.sum()), "prevalence": float(y.mean()), "ap": est,
                     "ap_lower": b.lower, "ap_upper": b.upper, "ap_reliable": b.reliable,
                     "ap_over_prevalence": est / float(y.mean()), "auroc": auroc(y, s)})
    return pd.DataFrame(rows)


def run_a11(fold_score_files: dict[str, str | Path], out_dir: str | Path, **kw) -> pd.DataFrame:
    """``fold_score_files``: {source label (e.g. 'k01', 'k02'): parquet path}. Writes ``a11_average_precision.csv``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = [ap_table(pd.read_parquet(p), **kw).assign(source=label) for label, p in fold_score_files.items()]
    t = pd.concat(parts, ignore_index=True)
    t.assign(status=POST_LOCK).to_csv(out / "a11_average_precision.csv", index=False)
    return t
