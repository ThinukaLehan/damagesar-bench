"""A2 (Plan v2): nested label-free recalibration, correcting E1.

**E1.** In v1 (``recal/prevalence.estimate_all``) target event *e* is calibrated on the other events' held-out
scores. Each of those came from a probe trained on every other event, *e* included, so *e*'s labels reached the
calibration indirectly.

**Rule here.** For target *e* and each source event *s* (labelled events of the source roles, *s* != *e*), the
source scores of *s* come from a probe trained on the regime's training pool **without both e and s**. The target's
scores are its ordinary held-out scores (probe trained without *e*). The v1 estimators, abstain rule and gate are
applied unchanged (``estimate_event``, ``c3_gate``).

Training pool of a regime: every event that may train a probe in that regime, i.e. the training events of the
ordinary probe for *e* plus *e* itself (development regime: development + secondary events with units;
locked regime: every event with units).

Added sensitivity (not part of the gate):

* **soft BBSE**: ``(q - m0) / (m1 - m0)``, clipped to [0, 1], where ``q`` is the mean Platt-calibrated target
  posterior and ``m1``, ``m0`` the mean calibrated source posteriors of damaged and intact buildings; abstains when
  ``m1 - m0 < 0.2``;
* **hard BBSE at a source-chosen threshold**: the threshold that maximises TPR - FPR on the nested source scores
  (ties: the smallest such threshold).

Every nested fit is checked: no probe that produced a source score was trained on the target event or on its own
source event (``assert_nested``).
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date

import numpy as np
import pandas as pd

from ..config import EventsConfig
from ..contracts import split_events
from ..data.splits import Fold, usable_for_training
from ..probe.logistic import ProbeFit, run_probes
from ..recal.prevalence import (EPS, MIN_YOUDEN, bbse_prior, c3_gate, em_prior, estimate_event, platt_apply,
                                platt_fit)

SOURCE_ROLES = ("development", "secondary")
BOUNDARY = 1e-3   # an EM estimate this close to 0 or 1 is reported as "at the boundary"


class NestedError(RuntimeError):
    pass


def training_pool(fold_scores: pd.DataFrame, target: str) -> tuple[str, ...]:
    """The regime's training pool for ``target``: its ordinary probe's training events plus the target itself."""
    t = fold_scores.loc[fold_scores["event"] == target, "train_events"].unique()
    if len(t) != 1:
        raise NestedError(f"{target}: expected one training set in the fold scores, found {len(t)}")
    pool = split_events(t[0])
    if target in pool:
        raise NestedError(f"{target}: its ordinary probe was trained on it")
    return tuple(sorted(pool | {target}))


def source_events(events: EventsConfig, target: str, pool: tuple[str, ...],
                  roles: tuple[str, ...] = SOURCE_ROLES) -> list[str]:
    """Labelled events of the source roles in the pool, without the target."""
    return [s for s in sorted(pool) if s != target and events.events[s].role in roles
            and usable_for_training(s, events)]


def nested_folds(target: str, sources: list[str], pool: tuple[str, ...], events: EventsConfig) -> list[Fold]:
    return [Fold(held_out=s, held_out_role=events.events[s].role,
                 train=tuple(t for t in pool if t not in (target, s)), phase="nested") for s in sources]


def assert_nested(fits: list[ProbeFit], target: str) -> None:
    for f in fits:
        if target in f.train_events:
            raise NestedError(f"nested probe for source {f.held_out} was trained on the target {target}")
        if f.held_out in f.train_events:
            raise NestedError(f"nested probe for source {f.held_out} was trained on itself")


def nested_source_scores(features: pd.DataFrame, events: EventsConfig, target: str, pool: tuple[str, ...],
                         *, today: date | None = None, seed: int = 0,
                         roles: tuple[str, ...] = SOURCE_ROLES) -> tuple[pd.DataFrame, list[ProbeFit]]:
    """Held-out scores of every source event for ``target``, from probes trained without the target and the source.

    ``features``: one (encoder, pooling) setting, every event of the pool.
    """
    sources = source_events(events, target, pool, roles)
    if not sources:
        raise NestedError(f"{target}: no source events")
    scores, fits = run_probes(features, events, today, seed=seed, folds=nested_folds(target, sources, pool, events))
    assert_nested(fits, target)
    if sorted(scores["event"].unique()) != sources:
        raise NestedError(f"{target}: nested scores cover {sorted(scores['event'].unique())}, expected {sources}")
    if scores["train_events"].map(lambda t: target in split_events(t)).any():
        raise NestedError(f"{target}: a nested score came from a probe trained on the target")
    return scores.assign(target=target), fits


def youden_threshold(scores: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(threshold, tpr, fpr) maximising tpr - fpr for the rule ``score >= threshold`` (ties: smallest threshold)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=bool)
    if y.all() or not y.any():
        raise NestedError("the source needs both classes")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]          # last index of each distinct score
    tpr = tp[last] / y.sum()
    fpr = fp[last] / (~y).sum()
    thr = s_sorted[last]
    j = tpr - fpr
    best = np.flatnonzero(np.isclose(j, j.max(), rtol=0, atol=1e-12))
    k = best[np.argmin(thr[best])]
    return float(thr[k]), float(tpr[k]), float(fpr[k])


def extras(target_scores: np.ndarray, source_scores: np.ndarray, source_y: np.ndarray,
           target_y: np.ndarray | None = None) -> dict:
    """Soft BBSE, hard BBSE at the source-chosen threshold, Platt parameters and EM details for one target."""
    s_src = np.asarray(source_scores, dtype=float)
    y_src = np.asarray(source_y, dtype=bool)
    s_tgt = np.asarray(target_scores, dtype=float)
    pi_s = float(y_src.mean())
    a, b = platt_fit(s_src, y_src)
    p_src, p_tgt = platt_apply(s_src, a, b), platt_apply(s_tgt, a, b)
    em, em_iter = em_prior(p_tgt, pi_s)
    m1, m0 = float(p_src[y_src].mean()), float(p_src[~y_src].mean())
    q = float(p_tgt.mean())
    soft_abstain = not (m1 - m0) >= MIN_YOUDEN
    soft = float(np.clip((q - m0) / (m1 - m0), 0.0, 1.0)) if (m1 - m0) > EPS else float("nan")
    thr, tpr_t, fpr_t = youden_threshold(s_src, y_src)
    hard = bbse_prior(float((s_tgt >= thr).mean()), tpr_t, fpr_t)
    true = float(np.asarray(target_y, dtype=bool).mean()) if target_y is not None else float("nan")

    def err(est):
        return abs(est - true) if np.isfinite(est) and np.isfinite(true) else float("nan")

    def rel(est):
        return abs(est - true) / true if np.isfinite(est) and np.isfinite(true) and true > 0 else float("nan")

    return {
        "platt_a": a, "platt_b": b, "em_iterations": em_iter,
        "em_at_boundary": bool(em < BOUNDARY or em > 1 - BOUNDARY),
        "soft_m1": m1, "soft_m0": m0, "soft_q": q, "soft_bbse": soft, "soft_abstain": soft_abstain,
        "soft_abs_error": err(soft) if not soft_abstain else float("nan"),
        "soft_rel_error": rel(soft) if not soft_abstain else float("nan"),
        "src_threshold": thr, "src_threshold_tpr": tpr_t, "src_threshold_fpr": fpr_t,
        "bbse_src_threshold": hard, "bbse_src_threshold_abs_error": err(hard),
        "bbse_src_threshold_rel_error": rel(hard),
    }


def class_means_by_source(source: pd.DataFrame, a: float, b: float) -> pd.DataFrame:
    """Mean raw and Platt-calibrated source score of each class per source event (label-shift check)."""
    rows = []
    for ev, g in source.groupby("event", sort=True):
        y = g["damaged"].astype(bool).to_numpy()
        s = g["score"].to_numpy(float)
        p = platt_apply(s, a, b)
        for cls, m in (("damaged", y), ("intact", ~y)):
            rows.append({"source_event": ev, "class": cls, "n": int(m.sum()),
                         "mean_score": float(s[m].mean()) if m.any() else float("nan"),
                         "mean_calibrated": float(p[m].mean()) if m.any() else float("nan")})
    return pd.DataFrame(rows)


def nested_c3(features: pd.DataFrame, fold_scores: pd.DataFrame, events: EventsConfig, targets: list[str], *,
              today: date | None = None, seed: int = 0,
              roles: tuple[str, ...] = SOURCE_ROLES) -> dict[str, pd.DataFrame]:
    """A2 for one (encoder, pooling) setting.

    ``features``: that setting's building features for every event of the regime's pool.
    ``fold_scores``: the same setting's ordinary held-out scores (the target scores come from here).

    Returns ``estimates`` (one row per target: the v1 estimate fields plus the extras), ``source_scores`` (every
    nested source score, with its target), ``class_means`` and ``fits`` (one row per nested probe).
    """
    settings = features[["encoder", "pooling"]].drop_duplicates()
    if len(settings) != 1:
        raise NestedError(f"give one (encoder, pooling) setting, got {len(settings)}")
    enc, pool_name = settings.iloc[0]
    fs = fold_scores[(fold_scores["encoder"] == enc) & (fold_scores["pooling"] == pool_name)]
    if fs.empty:
        raise NestedError(f"no ordinary fold scores for {enc}/{pool_name}")
    est_rows, src_parts, mean_parts, fit_rows = [], [], [], []
    for e in targets:
        pool = training_pool(fs, e)
        src, fits = nested_source_scores(features, events, e, pool, today=today, seed=seed, roles=roles)
        tgt = fs[fs["event"] == e]
        if tgt["damaged"].isna().any():
            raise NestedError(f"{e}: target labels are needed to score the estimate (after the fact)")
        y_t = tgt["damaged"].astype(bool).to_numpy()
        s_src, y_src = src["score"].to_numpy(float), src["damaged"].astype(bool).to_numpy()
        r = estimate_event(tgt["score"].to_numpy(float), s_src, y_src, e, y_t)
        x = extras(tgt["score"].to_numpy(float), s_src, y_src, y_t)
        abs_err = abs(r.estimate - r.true_prevalence) if not r.abstain else float("nan")
        est_rows.append({"encoder": enc, "pooling": pool_name, **asdict(r), "abs_error": abs_err,
                         "sources": "+".join(sorted(src["event"].unique())),
                         "source_tpr_0_5": float((s_src >= 0.5)[y_src].mean()),
                         "source_fpr_0_5": float((s_src >= 0.5)[~y_src].mean()), **x})
        src_parts.append(src)
        mean_parts.append(class_means_by_source(src, x["platt_a"], x["platt_b"]).assign(target=e))
        fit_rows += [{"target": e, **asdict(f), "train_events": "+".join(f.train_events)} for f in fits]
    estimates = pd.DataFrame(est_rows)
    return {"estimates": estimates, "source_scores": pd.concat(src_parts, ignore_index=True),
            "class_means": pd.concat(mean_parts, ignore_index=True), "fits": pd.DataFrame(fit_rows)}


def gate(estimates: pd.DataFrame) -> dict:
    """The v1 C3 gate on the nested estimates (development regime only)."""
    g = c3_gate(estimates)
    return {**asdict(g), "passed": g.passed}
