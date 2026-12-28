"""A10 (Plan v2 addendum): the b02 texture + random forest reference in the locked regime.

Features: the b02 pipeline unchanged (``baselines.texture``), extracted for the five confirmatory events; the
development and secondary events use the saved b02 features. Building keys and counts must equal the k02
building table (``check_keys``); if not, the difference is reported and only matching buildings are used.
Model: the b02 forest (300 trees, minimum leaf 5, ``max_features="sqrt"``, balanced subsample weights, seed 0),
no tuning. Regime: each of the 11 labelled events held out; the forest trains on the other ten.

Reported: per-event AUROC and AP with 95% tile-cluster bootstrap intervals for all 11 events, and on the 5
confirmatory events satellite ViT-L - texture and ImageNet ViT-B - texture (97.5% t-interval, v1 decision table,
post-lock exploratory) with the saved k02 scores for the encoders.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..baselines.texture import ENCODER, leave_one_event_out
from ..config import EventsConfig
from ..contracts import KEYS
from ..stats.compare import compare, event_metrics
from . import POST_LOCK

POOLINGS = ("footprint", "footprint_ctx32m")
ALL_ROLES = ("confirmatory", "development", "secondary")
LEVEL = 0.975
SAT = ("dinov3_vitl16_sat@native", "outline")
IMN = ("imagenet_vitb16@native", "outline")


def check_keys(texture: pd.DataFrame, buildings: pd.DataFrame) -> dict:
    """Compare the texture table's buildings with the k02 building table (kept buildings only)."""
    kept = buildings[buildings["excluded_reason"].isna()] if "excluded_reason" in buildings else buildings
    a = set(map(tuple, texture[list(KEYS)].astype(str).to_numpy()))
    b = set(map(tuple, kept[list(KEYS)].astype(str).to_numpy()))
    per_event = {}
    for ev in sorted({k[0] for k in a | b}):
        ae, be = {k for k in a if k[0] == ev}, {k for k in b if k[0] == ev}
        per_event[ev] = {"texture": len(ae), "k02": len(be), "only_texture": len(ae - be),
                         "only_k02": len(be - ae)}
    return {"equal": a == b, "per_event": per_event, "matching": len(a & b)}


def labelled_events(events: EventsConfig) -> list[str]:
    return sorted(k for k, e in events.events.items() if e.units != "none")


def run_a10(texture: pd.DataFrame, k02_scores: pd.DataFrame, events: EventsConfig, out_dir: str | Path, *,
            buildings: pd.DataFrame | None = None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = None
    if buildings is not None:
        keys = check_keys(texture, buildings)
        (out / "a10_key_check.json").write_text(json.dumps({**keys, "status": POST_LOCK}, indent=1) + "\n",
                                                encoding="utf-8")
        if not keys["equal"]:
            kept = buildings[buildings["excluded_reason"].isna()] if "excluded_reason" in buildings else buildings
            m = texture[list(KEYS)].astype(str).merge(kept[list(KEYS)].astype(str).drop_duplicates(),
                                                      how="left", indicator=True)["_merge"].eq("both").to_numpy()
            texture = texture[m]
            log(f"keys differ from k02: {len(m) - int(m.sum())} texture rows dropped, see a10_key_check.json")
    held = labelled_events(events)
    fs = pd.concat([leave_one_event_out(texture, held, p, train_roles=ALL_ROLES, log=log) for p in POOLINGS],
                   ignore_index=True)
    fs.assign(status=POST_LOCK).to_parquet(out / "a10_fold_scores.parquet", index=False)
    m_tx = event_metrics(fs, events, n_boot=2000, seed=0)
    enc = k02_scores[[(e, p) in (SAT, IMN) for e, p in zip(k02_scores["encoder"], k02_scores["pooling"])]]
    m_enc = event_metrics(enc, events, n_boot=2000, seed=0)
    metrics = pd.concat([m_tx, m_enc], ignore_index=True)
    metrics.assign(status=POST_LOCK).to_csv(out / "a10_event_metrics.csv", index=False)
    conf = sorted(events.keys_with_role("confirmatory"))
    rows = []
    for pool in POOLINGS:
        for a in (SAT, IMN):
            c = compare(metrics, a, (ENCODER, pool), events=conf, level=LEVEL)
            rows.append({"comparison": f"{a[0]}/{a[1]} - {ENCODER}/{pool}", "events": "+".join(conf),
                         "estimate": c.interval.estimate, "lower": c.interval.lower, "upper": c.interval.upper,
                         "level": LEVEL, "verdict": c.verdict.meaning, "sign_flip_p": c.sign_flip.p_value,
                         "gains": json.dumps({k: round(float(v), 6) for k, v in c.gains.items()})})
    comps = pd.DataFrame(rows)
    comps.assign(status=POST_LOCK).to_csv(out / "a10_comparisons.csv", index=False)
    return {"fold_scores": fs, "metrics": metrics, "comparisons": comps, "key_check": keys}
