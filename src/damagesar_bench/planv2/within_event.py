"""D3 (Plan v2 deviation, 18 Dec 2026): within-event diagnostic. Post-hoc, not registered; recorded in
``docs/preregistration_v2.md`` §7 before it was run. It changes no verdict (RQ1, Gate 1, C3).

Question: in an event where the held-out probe scores below chance, is the damage signal in the frozen features
*missing*, or *present but pointing the other way* from the events the probe was trained on?

For each (encoder, pooling, event) and two tasks,

* ``damaged``: damaged or destroyed against intact (the benchmark's label);
* ``destroyed``: destroyed against intact, damaged-only buildings left out, only where the event has at least
  ``MIN_DESTROYED`` destroyed and ``MIN_INTACT`` intact buildings (the A3 rule);

the *same probe* as the benchmark (``probe.logistic``: L2 logistic regression, C = 1, class-balanced, scaler fit
on the training rows only) is trained on the event's own buildings in ``N_FOLDS``-fold cross-validation with whole
tiles kept together (stratified by label, seed ``SEED``). Each building is scored once, by the fold that did not
train on its tile; the AUROC of these out-of-fold scores is the *within-event* AUROC. It is compared with the
*held-out* AUROC of the same buildings from the saved locked-regime scores (k02: every event held out, probes
trained on the other ten). For the ``destroyed`` task the held-out AUROC uses the saved damaged-vs-intact scores
on the same subset, exactly as A3's destroyed-only AUROC.

Both AUROCs get a ``LEVEL`` tile-cluster bootstrap interval (``stats.bootstrap``). The bootstrap of the
within-event AUROC resamples tiles of the out-of-fold scores; it does not refit the folds.

Reading (fixed before the run; each row gets exactly one):

* ``reversed``: within-event interval above 0.5 and held-out interval below 0.5;
* ``transfers``: within-event interval above 0.5 and held-out interval above 0.5;
* ``no within-event signal``: within-event interval reaches 0.5 or lies below it;
* ``unclear``: within-event interval above 0.5 and held-out interval contains 0.5.

An event-task is left out (``included = False``, with the reason) when any test fold has fewer than
``MIN_PER_FOLD`` positive or negative buildings, or when a probe does not converge.

D3a (18 Dec 2026, recorded before its run): the first D3 run assigned tiles to folds with scikit-learn's
``StratifiedGroupKFold`` (``FOLD_RULES["stratified_group"]``), whose assignment differs between library versions;
under Colab's version some events got a test fold without enough positives and were left out. D3a reruns all
rows with ``balanced_tile_folds`` (``FOLD_RULES["balanced_tiles"]``), a fixed rule that does not depend on any
library or on row order; its table is the reported one, the D3 table stays on record, and ``compare_runs`` counts
the readings that differ between the two.

Caveats, stated with the result: a within-event score uses the target event's labels, so it is not an
unseen-event result; with damage concentrated in few tiles (Beirut: 13 of 111 tiles) a probe can partly learn
place rather than damage even with tile-grouped folds.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EventsConfig
from ..contracts import KEYS, feature_columns, validate_building_features
from ..data.buildings import DESTROYED, INTACT
from ..probe.logistic import ProbeError, _fit_predict
from ..stats.bootstrap import cluster_bootstrap_auc
from . import POST_LOCK

N_FOLDS = 5
MIN_PER_FOLD = 10
MIN_DESTROYED = 100
MIN_INTACT = 100
LEVEL = 0.95
N_BOOT = 2000
SEED = 0
TASKS = ("damaged", "destroyed")
READINGS = ("reversed", "transfers", "no within-event signal", "unclear")
D3_MARKER = "**D3 (18 Dec 2026)"
D3A_MARKER = "**D3a (18 Dec 2026)"
FOLD_RULES = ("stratified_group", "balanced_tiles")
RUN_LABELS = {"stratified_group": ("d3", "D3 (post-hoc diagnostic, not registered)"),
              "balanced_tiles": ("d3a", "D3a (D3 rerun with balanced tile folds; post-hoc diagnostic, not "
                                        "registered)")}


class WithinEventError(ValueError):
    pass


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    reliable: bool


def check_d3_recorded(repo_root: str | Path, fold_rule: str = "stratified_group") -> None:
    """Refuse to run unless deviation D3 (and, for the balanced-tile rule, D3a) is written in Plan v2: each must be
    recorded before its run."""
    text = (Path(repo_root) / "docs" / "preregistration_v2.md").read_text(encoding="utf-8")
    if D3_MARKER not in text:
        raise WithinEventError("Plan v2 does not record deviation D3; record it before running this diagnostic")
    if fold_rule == "balanced_tiles" and D3A_MARKER not in text:
        raise WithinEventError("Plan v2 does not record deviation D3a; record it before running with balanced "
                               "tile folds")


def reading(within: Interval, held: Interval) -> str:
    """The pre-fixed reading of one event-task (see the module docstring)."""
    if not within.lower > 0.5:
        return "no within-event signal"
    if held.upper < 0.5:
        return "reversed"
    if held.lower > 0.5:
        return "transfers"
    return "unclear"


def tile_folds(tiles, y, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold number (0 .. n_folds-1) for every row; all rows of a tile share one fold, folds stratified by label."""
    from sklearn.model_selection import StratifiedGroupKFold

    tiles, y = np.asarray(tiles), np.asarray(y, dtype=int)
    if len(tiles) != len(y):
        raise WithinEventError("tiles and labels differ in length")
    if len(np.unique(tiles)) < n_folds:
        raise WithinEventError(f"fewer than {n_folds} tiles")
    fold = np.full(len(y), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y, tiles)):
        fold[test] = k
    if (fold < 0).any():
        raise WithinEventError("a row was not assigned to a fold")
    return fold


def balanced_tile_folds(tiles, y, n_folds: int = N_FOLDS) -> np.ndarray:
    """D3a: fold number for every row, all rows of a tile in one fold, by a fixed rule that uses no random numbers
    and no library. Tiles are taken in order of most positives, then most rows, then tile id. A tile with positives
    goes to the fold with the fewest positives so far (then the fewest negatives, then the lowest fold number); a
    tile without positives goes to the fold with the fewest negatives so far (then the fewest positives, then the
    lowest fold number). Positives and negatives are thus each spread over the folds as evenly as whole tiles
    allow, and the result does not depend on the row order."""
    tiles, y = np.asarray(tiles), np.asarray(y, dtype=bool)
    if len(tiles) != len(y):
        raise WithinEventError("tiles and labels differ in length")
    stats = (pd.DataFrame({"tile": tiles.astype(str), "pos": y.astype(int)})
             .groupby("tile", sort=True)["pos"].agg(["sum", "size"]).reset_index())
    if len(stats) < n_folds:
        raise WithinEventError(f"fewer than {n_folds} tiles")
    stats = stats.sort_values(["sum", "size", "tile"], ascending=[False, False, True], kind="mergesort")
    pos, neg = [0] * n_folds, [0] * n_folds
    fold_of = {}
    for tile, n_pos, n in zip(stats["tile"], stats["sum"], stats["size"]):
        if n_pos > 0:
            k = min(range(n_folds), key=lambda j: (pos[j], neg[j], j))
        else:
            k = min(range(n_folds), key=lambda j: (neg[j], pos[j], j))
        fold_of[tile] = k
        pos[k] += int(n_pos)
        neg[k] += int(n - n_pos)
    return np.array([fold_of[t] for t in tiles.astype(str)], dtype=int)


def assign_folds(tiles, y, fold_rule: str, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    if fold_rule == "stratified_group":
        return tile_folds(tiles, y, n_folds, seed)
    if fold_rule == "balanced_tiles":
        return balanced_tile_folds(tiles, y, n_folds)
    raise WithinEventError(f"unknown fold rule {fold_rule!r}; one of {FOLD_RULES}")


def fold_counts(fold: np.ndarray, y) -> tuple[int, int]:
    """(fewest positives, fewest negatives) in any test fold."""
    y = np.asarray(y, dtype=bool)
    ks = np.unique(fold)
    return (int(min(y[fold == k].sum() for k in ks)), int(min((~y[fold == k]).sum() for k in ks)))


def out_of_fold_scores(x: np.ndarray, y, fold: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, int]:
    """Each row scored by the probe trained on the other folds; returns the scores and the most lbfgs iterations."""
    y = np.asarray(y, dtype=bool)
    score = np.full(len(y), np.nan)
    most = 0
    for k in np.unique(fold):
        test = fold == k
        s, n_iter = _fit_predict(x[~test], y[~test], x[test], seed)
        score[test] = s
        most = max(most, n_iter)
    if np.isnan(score).any():
        raise WithinEventError("a row has no out-of-fold score")
    return score, most


def _interval(y, score, tiles, n_boot: int, seed: int) -> Interval:
    b = cluster_bootstrap_auc(np.asarray(y, dtype=int), score, tiles, n_boot=n_boot, level=LEVEL, seed=seed)
    return Interval(b.estimate, b.lower, b.upper, b.reliable)


def _task_rows(rows: pd.DataFrame, task: str) -> tuple[pd.Series, str]:
    """(mask over ``rows``, reason if the task cannot run) for a task; ``rows`` carry ``damage_class``."""
    c = rows["damage_class"].astype(int)
    if task == "damaged":
        return pd.Series(True, index=rows.index), ""
    if task == "destroyed":
        n_d, n_i = int((c == DESTROYED).sum()), int((c == INTACT).sum())
        keep = c.isin([INTACT, DESTROYED])
        if n_d < MIN_DESTROYED or n_i < MIN_INTACT:
            return keep, f"{n_d} destroyed and {n_i} intact (need {MIN_DESTROYED} and {MIN_INTACT})"
        return keep, ""
    raise WithinEventError(f"unknown task {task!r}")


def within_event_setting(block: pd.DataFrame, held: pd.DataFrame, classes: pd.DataFrame, *,
                         n_folds: int = N_FOLDS, n_boot: int = N_BOOT, seed: int = SEED,
                         fold_rule: str = "stratified_group") -> pd.DataFrame:
    """D3 rows for one (encoder, pooling): ``block`` its building features, ``held`` its saved held-out scores,
    ``classes`` the building table's (event, tile_id, instance_id, damage_class)."""
    enc, pool = block["encoder"].iloc[0], block["pooling"].iloc[0]
    feats = feature_columns(block)
    if not feats:
        raise WithinEventError(f"{enc}/{pool}: no feature columns")
    lab = block[block["damaged"].notna()]
    lab = lab.merge(classes, on=list(KEYS), how="left", validate="one_to_one")
    if lab["damage_class"].isna().any():
        raise WithinEventError(f"{enc}/{pool}: labelled buildings without a damage class")
    if ((lab["damage_class"].astype(int) >= 1) != lab["damaged"].astype(bool)).any():
        raise WithinEventError(f"{enc}/{pool}: damage_class disagrees with the 'damaged' label")
    h = held[(held["encoder"] == enc) & (held["pooling"] == pool) & held["damaged"].notna()]
    rows = []
    for ev, g in lab.groupby("event", sort=True):
        hg = h[h["event"] == ev]
        if hg.empty:
            raise WithinEventError(f"{enc}/{pool}/{ev}: no saved held-out scores")
        if hg["train_events"].str.split("+").apply(lambda t: ev in t).any():
            raise WithinEventError(f"{enc}/{pool}/{ev}: the saved held-out probe trained on the event itself")
        hk = set(map(tuple, hg[list(KEYS)].to_numpy()))
        if hk != set(map(tuple, g[list(KEYS)].to_numpy())) or len(hk) != len(hg):
            raise WithinEventError(f"{enc}/{pool}/{ev}: held-out scores do not cover the same buildings")
        g = g.merge(hg[[*KEYS, "score", "train_events"]], on=list(KEYS), how="left", validate="one_to_one")
        for task in TASKS:
            mask, why = _task_rows(g, task)
            t = g[mask]
            y = ((t["damage_class"].astype(int) == DESTROYED) if task == "destroyed"
                 else t["damaged"].astype(bool)).to_numpy()
            row = {"encoder": enc, "pooling": pool, "event": ev, "role": g["role"].iloc[0], "task": task,
                   "n": len(t), "n_positive": int(y.sum()), "n_tiles": int(t["tile_id"].nunique()),
                   "n_tiles_with_positive": int(t.loc[y, "tile_id"].nunique()),
                   "held_out_train_events": g["train_events"].iloc[0], "fold_rule": fold_rule,
                   "n_folds": n_folds,
                   "min_positive_per_fold": np.nan, "min_negative_per_fold": np.nan, "max_lbfgs_iter": np.nan,
                   "within_auroc": np.nan, "within_lower": np.nan, "within_upper": np.nan,
                   "within_reliable": None, "held_auroc": np.nan, "held_lower": np.nan, "held_upper": np.nan,
                   "held_reliable": None, "included": False, "reading": "", "reason": why}
            if not why:
                fold = assign_folds(t["tile_id"].to_numpy(), y, fold_rule, n_folds, seed)
                mp, mn = fold_counts(fold, y)
                row["min_positive_per_fold"], row["min_negative_per_fold"] = mp, mn
                if mp < MIN_PER_FOLD or mn < MIN_PER_FOLD:
                    row["reason"] = f"a test fold has {mp} positive / {mn} negative (need {MIN_PER_FOLD} each)"
                else:
                    x = t[feats].to_numpy(dtype=float)
                    try:
                        oof, most = out_of_fold_scores(x, y, fold, seed)
                    except ProbeError as ex:
                        row["reason"] = f"probe did not converge: {ex}"
                        oof = None
                    del x
                    if oof is not None:
                        tiles = t["tile_id"].to_numpy()
                        wi = _interval(y, oof, tiles, n_boot, seed)
                        hi = _interval(y, t["score"].to_numpy(float), tiles, n_boot, seed)
                        row.update({"max_lbfgs_iter": most, "within_auroc": wi.estimate, "within_lower": wi.lower,
                                    "within_upper": wi.upper, "within_reliable": wi.reliable,
                                    "held_auroc": hi.estimate, "held_lower": hi.lower, "held_upper": hi.upper,
                                    "held_reliable": hi.reliable, "included": True, "reading": reading(wi, hi)})
            rows.append(row)
        gc.collect()
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> dict:
    """Counts of readings per (encoder, task), and the events behind each reading."""
    out = {}
    inc = table[table["included"]]
    for (enc, task), g in inc.groupby(["encoder", "task"], sort=True):
        out[f"{enc}/{task}"] = {r: sorted(g.loc[g["reading"] == r, "event"]) for r in READINGS}
    out["left_out"] = [f"{r.encoder}/{r.event}/{r.task}: {r.reason}"
                       for r in table[~table["included"]].itertuples()]
    return out


def run_within_event(feature_files: list[str | Path], held_out_scores: str | Path, buildings: pd.DataFrame,
                     events: EventsConfig, out_dir: str | Path, settings: list[tuple[str, str]], *,
                     repo_root: str | Path, today: date | None = None, n_folds: int = N_FOLDS,
                     n_boot: int = N_BOOT, seed: int = SEED, fold_rule: str = "stratified_group") -> dict:
    """D3 (or, with ``fold_rule="balanced_tiles"``, D3a) for each setting; writes ``<tag>_within_event.csv`` and
    ``<tag>_within_event_summary.json`` with tag ``d3`` or ``d3a``."""
    import json

    from ..run import read_setting

    if fold_rule not in FOLD_RULES:
        raise WithinEventError(f"unknown fold rule {fold_rule!r}; one of {FOLD_RULES}")
    check_d3_recorded(repo_root, fold_rule)
    tag, label = RUN_LABELS[fold_rule]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    need = {*KEYS, "damage_class"}
    if not need <= set(buildings.columns):
        raise WithinEventError(f"buildings need columns {sorted(need)}")
    classes = buildings[list(need)].dropna(subset=["damage_class"]).drop_duplicates(list(KEYS))
    held = pd.read_parquet(held_out_scores)
    parts = []
    for enc, pool in settings:
        block = read_setting(feature_files, enc, pool)
        validate_building_features(block, events, today)
        parts.append(within_event_setting(block, held, classes, n_folds=n_folds, n_boot=n_boot, seed=seed,
                                          fold_rule=fold_rule))
        del block
        gc.collect()
    table = pd.concat(parts, ignore_index=True)
    table.assign(status=POST_LOCK, deviation=label).to_csv(out / f"{tag}_within_event.csv", index=False)
    summary = {"settings": ["/".join(s) for s in settings], "fold_rule": fold_rule, "n_folds": n_folds,
               "min_per_fold": MIN_PER_FOLD, "level": LEVEL, "n_boot": n_boot, "seed": seed,
               "readings": summarise(table), "status": POST_LOCK, "deviation": label}
    (out / f"{tag}_within_event_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n",
                                                         encoding="utf-8")
    return {"table": table, "summary": summary}


def compare_runs(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Row by row, the D3 (``first``) and D3a (``second``) results for the same (encoder, pooling, event, task):
    inclusion and reading in each, and whether the reading changed. Rows included in only one run count as
    changed. Both tables must hold the same rows."""
    key = ["encoder", "pooling", "event", "task"]
    cols = [*key, "included", "reading", "within_auroc", "held_auroc"]
    a, b = first[cols].copy(), second[cols].copy()
    for t in (a, b):
        if t.duplicated(key).any():
            raise WithinEventError("a run table has a repeated row")
        t["reading"] = t["reading"].fillna("").astype(str)
    if set(map(tuple, a[key].to_numpy())) != set(map(tuple, b[key].to_numpy())):
        raise WithinEventError("the two runs do not hold the same rows")
    j = a.merge(b, on=key, suffixes=("_d3", "_d3a"), validate="one_to_one")
    j["same_reading"] = (j["included_d3"] == j["included_d3a"]) & (j["reading_d3"] == j["reading_d3a"])
    return j.sort_values(key).reset_index(drop=True)
