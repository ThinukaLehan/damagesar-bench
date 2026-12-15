"""A1 (Plan v2): fold and provenance ledger, and its automated assertions.

``fold_ledger`` turns a run folder (``fold_scores.parquet``, ``probe_fits.csv``, ``run_manifest.json``) into one row
per (run, setting, held-out event): regime, role, training events, buildings, positives, input hashes, git commit
and date. The assertions below raise ``LedgerError`` on the first failure:

1. ``assert_held_out_not_trained``: the held-out event is never in its probe's training events;
2. ``assert_buildings_unique``: every building appears once, and the tile ids of different events are disjoint;
3. ``tile_overlaps``: the georeferenced bounds of tiles of different events do not overlap (from the tile
   geotransforms, in longitude and latitude);
4. ``assert_refit_matches``: refitting one fold on its training rows only gives the saved held-out scores, so the
   scaler and probe saw no other rows;
5. ``assert_imagefree_label_free``: the image-free features do not change when the damage labels are shuffled;
6. (A2) every nested C3 fit excludes the target: ``nested_c3.assert_nested``.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EventsConfig
from ..contracts import KEYS, split_events
from ..data.splits import Fold
from ..probe.logistic import run_probes


class LedgerError(AssertionError):
    pass


# ---------------------------------------------------------------- the ledger

LEDGER_COLS = ("encoder", "pooling", "event", "role", "damaged", "train_events")


def infer_regime(scores: pd.DataFrame) -> str:
    """'locked' when a confirmatory event is held out, else 'development' (for runs without a manifest)."""
    return "locked" if (scores["role"] == "confirmatory").any() else "development"


def fold_ledger(run_dir: str | Path, run_id: str, regime: str | None = None, *, weights: dict | None = None,
                note: str = "") -> pd.DataFrame:
    """Ledger rows of one run folder; ``regime`` from the run manifest's phase, or inferred when missing."""
    d = Path(run_dir)
    scores = pd.read_parquet(d / "fold_scores.parquet")
    missing = [c for c in LEDGER_COLS if c not in scores.columns]
    if missing:
        raise LedgerError(f"{run_id}: not a fold-scores table (missing {missing})")
    man = json.loads((d / "run_manifest.json").read_text()) if (d / "run_manifest.json").exists() else {}
    regime = regime or man.get("phase") or infer_regime(scores)
    assert_held_out_not_trained(scores)
    rows = []
    for (enc, pool, ev), g in scores.groupby(["encoder", "pooling", "event"], sort=True):
        lab = g["damaged"].notna()
        rows.append({
            "run_id": run_id, "regime": regime, "encoder": enc, "pooling": pool, "held_out": ev,
            "role": g["role"].iloc[0], "train_events": g["train_events"].iloc[0],
            "n_train_events": len(split_events(g["train_events"].iloc[0])),
            "n_buildings": len(g), "n_positive": int(g.loc[lab, "damaged"].astype(bool).sum()),
            "git_commit": man.get("git_commit", ""), "run_date_utc": man.get("date", ""),
            "phase": man.get("phase", ""), "inputs_sha256": json.dumps(man.get("inputs", {})),
            "weights": json.dumps(weights or {}), "note": note})
    return pd.DataFrame(rows)


def event_exclusions(buildings: pd.DataFrame) -> pd.DataFrame:
    """Per event: buildings, kept, and excluded buildings by reason."""
    b = buildings.copy()
    b["excluded_reason"] = b["excluded_reason"].fillna("kept")
    t = b.pivot_table(index="event", columns="excluded_reason", values="instance_id", aggfunc="size", fill_value=0)
    t.insert(0, "buildings", t.sum(axis=1))
    return t.reset_index()


def timeline(v2_date: date | None = None, v2_doi: str = "") -> pd.DataFrame:
    """The reconciled order of events (dates in Asia/Colombo unless marked UTC)."""
    rows = [
        ("2026-10-31", "Audit of BRIGHT (Colab, before the repository): counts, offsets, raw-signal and "
                       "building-count AUROC on all events, confirmatory included", "EXPERIMENT_LOG.md; plan v1 §7"),
        ("2026-11-09", "Confirmatory labels locked in code (guard, contracts, folds)", "EXPERIMENT_LOG.md"),
        ("2026-11-22", "Plan v1 deposited on Zenodo (10.5281/zenodo.24443763); freeze record merged and tagged "
                       "prereg-freeze (commit 92fba68)", "docs/FREEZE.md"),
        ("2026-11-22/23", "k01 first run (12.7 GB runtime): out of memory before any result was written",
         "EXPERIMENT_LOG.md"),
        ("2026-11-23", "k01 rerun unchanged from the tag on a 51 GB runtime, 01:45-04:29; run folder dated "
                       "2026-11-22 (UTC)", "EXPERIMENT_LOG.md; run_manifest.json"),
        ("2026-12-15", "Plan v2 drafted; E1 confirmed in the code; k01 outputs checked (RQ1 recomputed)",
         "EXPERIMENT_LOG.md; plan v2 §2-3"),
    ]
    if v2_date is not None:
        rows.append((v2_date.isoformat(), f"Plan v2 deposited ({v2_doi}) and tagged prereg-v2", "docs/FREEZE.md"))
    return pd.DataFrame(rows, columns=["date", "event", "record"])


# ---------------------------------------------------------------- assertions

def assert_held_out_not_trained(fold_scores: pd.DataFrame) -> None:
    for (enc, pool, ev), g in fold_scores.groupby(["encoder", "pooling", "event"], sort=False):
        for t in g["train_events"].unique():
            if ev in split_events(t):
                raise LedgerError(f"{enc}/{pool}: held-out event {ev} is in its training events")


def assert_buildings_unique(buildings: pd.DataFrame) -> None:
    dup = buildings.duplicated(list(KEYS))
    if dup.any():
        raise LedgerError(f"{int(dup.sum())} duplicate buildings, e.g. {buildings.loc[dup, list(KEYS)].iloc[0].to_dict()}")
    per_tile = buildings.groupby("tile_id")["event"].nunique()
    if (per_tile > 1).any():
        raise LedgerError(f"tiles in more than one event: {per_tile[per_tile > 1].index[:5].tolist()}")


def read_tile_bounds(root: str | Path, tile_ids: list[str], events_of: dict[str, str]) -> pd.DataFrame:
    """Bounds of each SAR tile in longitude/latitude (EPSG:4326), from the GeoTIFF header only."""
    import rasterio
    from rasterio.warp import transform_bounds

    rows = []
    for t in tile_ids:
        with rasterio.open(Path(root) / "post-event" / f"{t}_post_disaster.tif") as ds:
            w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
        rows.append({"event": events_of[t], "tile_id": t, "west": w, "south": s, "east": e, "north": n})
    return pd.DataFrame(rows)


def tile_overlaps(bounds: pd.DataFrame) -> pd.DataFrame:
    """Pairs of tiles of different events whose bounds overlap (strictly: touching edges do not count)."""
    out = []
    ev = bounds.groupby("event").agg(west=("west", "min"), south=("south", "min"), east=("east", "max"),
                                     north=("north", "max"))
    names = list(ev.index)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = ev.loc[a], ev.loc[b]
            if A.west >= B.east or B.west >= A.east or A.south >= B.north or B.south >= A.north:
                continue
            ta, tb = bounds[bounds["event"] == a], bounds[bounds["event"] == b]
            wa, ea, sa, na = (ta[c].to_numpy()[:, None] for c in ("west", "east", "south", "north"))
            wb, eb, sb, nb = (tb[c].to_numpy()[None, :] for c in ("west", "east", "south", "north"))
            hit = (wa < eb) & (wb < ea) & (sa < nb) & (sb < na)
            for i_a, i_b in zip(*np.nonzero(hit)):
                out.append({"event_a": a, "tile_a": ta["tile_id"].iloc[i_a], "event_b": b,
                            "tile_b": tb["tile_id"].iloc[i_b]})
    return pd.DataFrame(out, columns=["event_a", "tile_a", "event_b", "tile_b"])


def assert_refit_matches(features: pd.DataFrame, fold_scores: pd.DataFrame, events: EventsConfig, held_out: str,
                         *, today: date | None = None, atol: float = 1e-3) -> float:
    """Refit the fold of ``held_out`` from its saved training events, on the training rows plus the held-out rows
    only, and compare with the saved scores. Returns the largest absolute difference: about 1e-12 with the same
    library versions; up to ``atol`` is accepted, since a newer solver version can move scores slightly while a
    probe that had seen other rows would move them by far more."""
    s = features[["encoder", "pooling"]].drop_duplicates()
    if len(s) != 1:
        raise LedgerError("give one (encoder, pooling) setting")
    enc, pool = s.iloc[0]
    saved = fold_scores[(fold_scores["encoder"] == enc) & (fold_scores["pooling"] == pool)
                        & (fold_scores["event"] == held_out)]
    if saved.empty:
        raise LedgerError(f"no saved scores for {enc}/{pool}/{held_out}")
    train = tuple(sorted(split_events(saved["train_events"].iloc[0])))
    fold = Fold(held_out, events.events[held_out].role, train, "refit-check")
    rows = features[features["event"].isin(set(train) | {held_out})]
    new, _ = run_probes(rows, events, today, folds=[fold])
    m = saved.merge(new, on=list(KEYS), suffixes=("_saved", "_new"), validate="one_to_one")
    if len(m) != len(saved):
        raise LedgerError(f"refit covers {len(m)} of {len(saved)} saved buildings")
    diff = float(np.max(np.abs(m["score_saved"].to_numpy(float) - m["score_new"].to_numpy(float))))
    if diff > atol:
        raise LedgerError(f"{enc}/{pool}/{held_out}: refit differs from the saved scores by {diff:.3g}")
    return diff


def assert_imagefree_label_free(buildings: pd.DataFrame, events: EventsConfig, today: date | None = None,
                                seed: int = 0) -> None:
    """The image-free features must not change when every label column is shuffled within its event."""
    from ..contracts import feature_columns
    from ..controls.imagefree import image_free_features

    a = image_free_features(buildings, events, today)
    b = buildings.copy()
    rng = np.random.default_rng(seed)
    for col in ("damage_class", "damaged", "raster_majority_class"):
        if col in b.columns:
            for ev, idx in b.groupby("event").groups.items():
                vals = b.loc[idx, col].to_numpy()
                b.loc[idx, col] = vals[rng.permutation(len(vals))]
    b2 = image_free_features(b, events, today)
    fa, fb = a.sort_values(list(KEYS)), b2.sort_values(list(KEYS))
    cols = feature_columns(a)
    if not np.array_equal(fa[cols].to_numpy(), fb[cols].to_numpy()):
        raise LedgerError("image-free features changed when the labels were shuffled")
