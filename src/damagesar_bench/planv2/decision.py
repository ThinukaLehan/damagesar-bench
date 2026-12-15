"""A3 (Plan v2): decision metrics from saved held-out scores (no new fits).

Per (encoder, pooling, event):

* kept buildings, positives and prevalence;
* average precision (scikit-learn definition, as ``stats.metrics.average_precision``), whose chance level is the
  prevalence;
* precision and recall among the 10% highest-scored buildings (an illustrative inspection budget): the top
  ``ceil(0.10 * n)`` buildings by score, ties broken by (tile_id, instance_id) so the result is reproducible;
* balanced accuracy, (TPR + TNR) / 2, at 0.5 and, where A2 gives one, at the source-chosen threshold;
* Brier score of the raw probe output and, where A2 gives Platt parameters, of the calibrated output;

plus a reliability table (10 equal-count bins by score rank) and, separately, the destroyed-only AUROC.

Nothing here is a verdict: across events only the mean and SD are given.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..data.buildings import DESTROYED, INTACT
from ..recal.prevalence import platt_apply
from ..stats.metrics import auroc, average_precision

TOP_SHARE = 0.10
N_BINS = 10
MIN_DESTROYED = 100
MIN_INTACT = 100
GROUP = ["encoder", "pooling", "event"]


class DecisionError(ValueError):
    pass


def _labelled(fold_scores: pd.DataFrame) -> pd.DataFrame:
    s = fold_scores[fold_scores["damaged"].notna()].copy()
    if s.empty:
        raise DecisionError("no labelled scores")
    s["y"] = s["damaged"].astype(bool)
    return s


def ranked(g: pd.DataFrame) -> pd.DataFrame:
    """Rows sorted by score (highest first), ties by (tile_id, instance_id)."""
    return g.sort_values(["score", "tile_id", "instance_id"], ascending=[False, True, True], kind="mergesort")


def top_share(y_ranked: np.ndarray, share: float = TOP_SHARE) -> tuple[int, float, float]:
    """(k, precision, recall) among the first ``ceil(share * n)`` buildings of a ranked label vector."""
    y = np.asarray(y_ranked, dtype=bool)
    n = len(y)
    if n == 0:
        raise DecisionError("empty event")
    k = max(1, math.ceil(round(share * n, 9)))
    hit = int(y[:k].sum())
    pos = int(y.sum())
    return k, hit / k, (hit / pos if pos else float("nan"))


def balanced_accuracy(y: np.ndarray, score: np.ndarray, threshold: float) -> float:
    y = np.asarray(y, dtype=bool)
    hat = np.asarray(score, dtype=float) >= threshold
    if y.all() or not y.any():
        return float("nan")
    return float((hat[y].mean() + (~hat[~y]).mean()) / 2)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def decision_metrics(fold_scores: pd.DataFrame, *, nested: pd.DataFrame | None = None,
                     run: str = "") -> pd.DataFrame:
    """One row per (encoder, pooling, event).

    ``nested``: A2 estimates (columns encoder, pooling, event, src_threshold, platt_a, platt_b); where a row matches,
    the balanced accuracy at the source-chosen threshold and the calibrated Brier score are added.
    """
    s = _labelled(fold_scores)
    nest = {}
    if nested is not None and len(nested):
        for r in nested.itertuples(index=False):
            nest[(r.encoder, r.pooling, r.event)] = (float(r.src_threshold), float(r.platt_a), float(r.platt_b))
    rows = []
    for (enc, pool, ev), g in s.groupby(GROUP, sort=True):
        g = ranked(g)
        y = g["y"].to_numpy()
        sc = g["score"].to_numpy(float)
        k, prec, rec = top_share(y)
        row = {"run": run, "encoder": enc, "pooling": pool, "event": ev, "role": g["role"].iloc[0],
               "n": len(g), "n_damaged": int(y.sum()), "prevalence": float(y.mean()),
               "auroc": auroc(y, sc) if 0 < y.sum() < len(y) else float("nan"),
               "ap": average_precision(y, sc) if 0 < y.sum() < len(y) else float("nan"),
               "top_k": k, "top10_precision": prec, "top10_recall": rec,
               "balanced_acc_0_5": balanced_accuracy(y, sc, 0.5),
               "brier_raw": brier(y, sc),
               "src_threshold": float("nan"), "balanced_acc_src_threshold": float("nan"),
               "brier_calibrated": float("nan")}
        if (enc, pool, ev) in nest:
            thr, a, b = nest[(enc, pool, ev)]
            row.update(src_threshold=thr, balanced_acc_src_threshold=balanced_accuracy(y, sc, thr),
                       brier_calibrated=brier(y, platt_apply(sc, a, b)))
        rows.append(row)
    return pd.DataFrame(rows)


def summary_over_events(metrics: pd.DataFrame, events: list[str] | None = None) -> pd.DataFrame:
    """Mean and SD over events per (run, encoder, pooling) for every numeric metric (no verdict)."""
    m = metrics if events is None else metrics[metrics["event"].isin(events)]
    cols = ["prevalence", "auroc", "ap", "top10_precision", "top10_recall", "balanced_acc_0_5",
            "balanced_acc_src_threshold", "brier_raw", "brier_calibrated"]
    g = m.groupby(["run", "encoder", "pooling"], sort=True)
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.join(g["event"].agg(lambda e: "+".join(sorted(e))).rename("events")).reset_index()


def reliability(fold_scores: pd.DataFrame, n_bins: int = N_BINS, *, calibrate: pd.DataFrame | None = None,
                run: str = "") -> pd.DataFrame:
    """Equal-count bins by score rank (bin = floor(rank * n_bins / n), ties by tile and instance) per
    (encoder, pooling, event): mean predicted value and observed damaged share. ``calibrate``: as ``nested`` in
    ``decision_metrics``, to bin the Platt-calibrated output instead of the raw score."""
    s = _labelled(fold_scores)
    cal = {}
    if calibrate is not None and len(calibrate):
        cal = {(r.encoder, r.pooling, r.event): (float(r.platt_a), float(r.platt_b))
               for r in calibrate.itertuples(index=False)}
    rows = []
    for (enc, pool, ev), g in s.groupby(GROUP, sort=True):
        if calibrate is not None and (enc, pool, ev) not in cal:
            continue
        g = ranked(g).iloc[::-1]                   # lowest score first
        sc = g["score"].to_numpy(float)
        if calibrate is not None:
            sc = platt_apply(sc, *cal[(enc, pool, ev)])
        y = g["y"].to_numpy()
        n = len(g)
        b = (np.arange(n) * n_bins) // n
        for k in range(n_bins):
            m = b == k
            if m.any():
                rows.append({"run": run, "encoder": enc, "pooling": pool, "event": ev, "bin": k,
                             "output": "calibrated" if calibrate is not None else "raw",
                             "n": int(m.sum()), "mean_predicted": float(sc[m].mean()),
                             "observed_share": float(y[m].mean())})
    return pd.DataFrame(rows)


def destroyed_only(fold_scores: pd.DataFrame, buildings: pd.DataFrame, *, min_destroyed: int = MIN_DESTROYED,
                   min_intact: int = MIN_INTACT, run: str = "") -> pd.DataFrame:
    """AUROC of destroyed against intact buildings (damaged-only left out), same scores, for events with at least
    ``min_destroyed`` destroyed and ``min_intact`` intact scored buildings. One row per (encoder, pooling, event);
    events below the counts get a row with ``included = False`` and no AUROC."""
    need = {"event", "tile_id", "instance_id", "damage_class"}
    if not need <= set(buildings.columns):
        raise DecisionError(f"buildings need columns {sorted(need)}")
    cls = buildings[list(need)].dropna(subset=["damage_class"])
    s = _labelled(fold_scores).merge(cls, on=["event", "tile_id", "instance_id"], how="left", validate="many_to_one")
    if s["damage_class"].isna().any():
        bad = s.loc[s["damage_class"].isna(), "event"].unique()
        raise DecisionError(f"scored buildings without a damage class in {sorted(bad)}")
    c = s["damage_class"].astype(int)
    if ((c >= 1) != s["y"]).any():
        raise DecisionError("damage_class disagrees with the 'damaged' label")
    rows = []
    for (enc, pool, ev), g in s.groupby(GROUP, sort=True):
        k = g["damage_class"].astype(int)
        keep = k.isin([INTACT, DESTROYED])
        n_d, n_i = int((k == DESTROYED).sum()), int((k == INTACT).sum())
        ok = n_d >= min_destroyed and n_i >= min_intact
        y = (k[keep] == DESTROYED).to_numpy()
        rows.append({"run": run, "encoder": enc, "pooling": pool, "event": ev, "n_destroyed": n_d, "n_intact": n_i,
                     "n_damaged_only_left_out": int((~keep).sum()), "included": ok,
                     "auroc_destroyed_vs_intact": auroc(y, g.loc[keep, "score"].to_numpy(float)) if ok
                     else float("nan")})
    return pd.DataFrame(rows)
