"""A4 (Plan v2): tables and summaries from the saved k01 outputs (no new fits).

* ``reproduce_comparison``: an event-level comparison recomputed from ``fold_scores.parquet`` alone (AUROC with
  mid-ranks, per-event gains, t-interval, the v1 decision table), checked against ``comparisons.csv``;
* ``paired_table``: the pre-registered per-event paired results (``rq1_per_event.csv``) as one table;
* ``leave_one_out``: the mean gain with each event left out (descriptive);
* ``random_effects``: Hartung-Knapp with the DerSimonian-Laird tau^2; within-event variance
  (bootstrap interval width / 3.92)^2, i.e. the 95% percentile interval read as +-1.96 SE (descriptive);
* ``per_event_gains`` / ``all_events_summary``: a comparison on every labelled event (descriptive; for RQ1 the
  satellite model was chosen on some of these events, so the summary is biased in its favour).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..stats.event_level import decide_interval, hartung_knapp, sign_flip_test, t_interval
from ..stats.metrics import auroc
from ..stats.supporting import one_sided_sign_flip

Z95_WIDTH = 2 * 1.959963984540054   # width of a 95% normal interval in SE units (3.92)


class LockedTablesError(ValueError):
    pass


def event_aurocs(fold_scores: pd.DataFrame, setting: tuple[str, str]) -> pd.Series:
    s = fold_scores[(fold_scores["encoder"] == setting[0]) & (fold_scores["pooling"] == setting[1])
                    & fold_scores["damaged"].notna()]
    if s.empty:
        raise LockedTablesError(f"no labelled scores for {setting[0]}/{setting[1]}")
    return pd.Series({ev: auroc(g["damaged"].astype(bool).to_numpy(), g["score"].to_numpy(float))
                      for ev, g in s.groupby("event", sort=True)}, dtype=float)


def per_event_gains(fold_scores: pd.DataFrame, a: tuple[str, str], b: tuple[str, str],
                    events: list[str] | None = None) -> pd.Series:
    ga, gb = event_aurocs(fold_scores, a), event_aurocs(fold_scores, b)
    common = sorted(set(ga.index) & set(gb.index)) if events is None else list(events)
    missing = [e for e in common if e not in ga.index or e not in gb.index]
    if missing:
        raise LockedTablesError(f"events missing for one setting: {missing}")
    return (ga.loc[common] - gb.loc[common]).rename("gain")


def summarise_gains(gains: pd.Series, level: float) -> dict:
    iv = t_interval(gains.to_numpy(), level)
    v = decide_interval(iv)
    sf = sign_flip_test(gains.to_numpy())
    return {"n_events": iv.n, "events": "+".join(gains.index), "estimate": iv.estimate, "lower": iv.lower,
            "upper": iv.upper, "level": level, "df": iv.df, "verdict_row": v.row, "verdict": v.meaning,
            "sign_flip_p": sf.p_value, "sign_flip_one_sided_p": one_sided_sign_flip(gains.to_numpy()),
            "gains": json.dumps({k: round(float(x), 6) for k, x in gains.items()})}


def reproduce_comparison(fold_scores: pd.DataFrame, comparisons: pd.DataFrame, label: str, *,
                         decimals: int = 4) -> dict:
    """Recompute one row of ``comparisons.csv`` from the fold scores; ``match`` is True when the estimate, the
    interval ends and the verdict agree to ``decimals`` decimals."""
    row = comparisons.set_index("label").loc[label]
    a, b = tuple(row["a"].split("/")), tuple(row["b"].split("/"))
    events = row["events"].split("+")
    got = summarise_gains(per_event_gains(fold_scores, a, b, events), float(row["level"]))
    match = (all(round(float(got[k]), decimals) == round(float(row[k]), decimals)
                 for k in ("estimate", "lower", "upper"))
             and int(got["verdict_row"]) == int(row["verdict_row"]))
    return {"label": label, "match": bool(match),
            **{f"saved_{k}": row[k] for k in ("estimate", "lower", "upper", "verdict")},
            **{f"recomputed_{k}": got[k] for k in ("estimate", "lower", "upper", "verdict")}}


def paired_table(per_event: pd.DataFrame, supporting: dict) -> pd.DataFrame:
    """The pre-registered per-event paired results, with the across-event supporting values on every row."""
    need = {"event", "n", "diff", "boot_lower", "boot_upper", "boot_reliable", "delong_se", "delong_p",
            "counts_for"}
    if not need <= set(per_event.columns):
        raise LockedTablesError(f"per-event table needs {sorted(need)}")
    t = per_event[sorted(need, key=list(per_event.columns).index)].copy()
    t["sign_flip_one_sided_p"] = supporting["sign_flip_one_sided_p"]
    t["n_events_a_better"] = supporting["n_a_better"]
    t["n_events_b_better"] = supporting["n_b_better"]
    return t


def leave_one_out(gains: pd.Series) -> pd.DataFrame:
    if len(gains) < 3:
        raise LockedTablesError("need at least 3 events")
    full = float(gains.mean())
    return pd.DataFrame([{"left_out": e, "mean_without": float(gains.drop(e).mean()),
                          "change": float(gains.drop(e).mean()) - full} for e in gains.index])


def random_effects(per_event: pd.DataFrame, level: float = 0.975) -> dict:
    """Hartung-Knapp summary of the per-event paired differences (descriptive)."""
    se = (per_event["boot_upper"] - per_event["boot_lower"]).to_numpy(float) / Z95_WIDTH
    if (se <= 0).any() or not np.isfinite(se).all():
        raise LockedTablesError("bootstrap intervals must have positive width")
    iv = hartung_knapp(per_event["diff"].to_numpy(float), se ** 2, level)
    return {"estimate": iv.estimate, "lower": iv.lower, "upper": iv.upper, "level": level, "df": iv.df,
            "method": iv.method, "events": "+".join(per_event["event"])}


def all_events_summary(fold_scores: pd.DataFrame, a: tuple[str, str], b: tuple[str, str],
                       level: float = 0.975) -> tuple[pd.Series, dict]:
    gains = per_event_gains(fold_scores, a, b)
    return gains, summarise_gains(gains, level)
