"""A9 (Plan v2 addendum, 28 Dec 2026): label budget. Post-lock exploratory; every setting below is fixed in
``docs/preregistration_v2_addendum.md`` §4 A9 and §6.

Question: probes trained on other events often fail to transfer. If a responder labels k whole tiles of the new
event, how quickly does a frozen probe recover, and do the other events' labels still help?

Locked regime only: the target event is held out and its sources are the other ten labelled events (the k02
folds, ``data.splits.make_folds`` after the freeze). For every feature set, target event, budget k and draw d:

* draw ``d`` picks ``k`` tiles of the target uniformly without replacement with ``numpy.random.default_rng(1000*k
  + d)`` from the target's tile ids in sorted order; the same draws are used for every feature set and setting;
* the *test* set is every target building whose tile was not drawn; all settings are scored on it (paired);
* **S0** source-only: the probe trained on the ten source events (no target labels), fitted once per event;
* **S1** target-only: the probe trained on the k labelled tiles; *not fittable* if they hold one class;
* **S2** source + target: the probe trained on the source rows plus the k labelled tiles (one class weight per
  class over all training rows, the v1 rule), warm-started from S0's coefficients (convex problem: only the run
  time changes; ``warm_start_check`` compares it with a cold start on synthetic data);
* a draw is *not evaluable* when its test set holds fewer than ``MIN_TEST`` damaged or intact buildings.

The probe is the v1 probe (``probe.logistic``): L2 logistic regression, C = 1, class-balanced, lbfgs up to 5,000
iterations, standardised on the training rows only. A probe that does not converge is recorded for that draw,
not dropped.

Readings (fixed in the addendum; ``summarise``):

1. *tiles needed*: per event and feature set, the smallest k at which the median S2 AUROC is within ``WITHIN``
   (secondary: ``WITHIN_SECONDARY``) of the within-event ceiling; "> 16" if none. Ceiling: the D3a within-event
   AUROC of the same features; for the image-free control (no D3a row) the same D3a code run inside A9 (§6, X1);
2. *do the other events help?*: per feature set and k, the number of the 5 confirmatory events whose median
   S2 - S1 (draws where S1 is fittable) is above / below 0; "helps" / "hurts" at ``HELP_MIN`` or more, else
   "mixed";
3. *does the image matter once labels exist?*: on S2 at k = 16 over the 5 confirmatory events, satellite ViT-L -
   ImageNet ViT-B and each encoder - image-free, with the event-level t-interval at ``LEVEL`` and the v1 decision
   table (post-lock exploratory);
4. *gain over source-only*: median S2 - S0 per event and k.
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EventsConfig
from ..contracts import validate_building_features
from ..data.splits import make_folds
from ..stats.event_level import decide_interval, t_interval
from ..stats.metrics import auroc, average_precision
from . import POST_LOCK

SAT = ("dinov3_vitl16_sat@native", "outline")
IMN = ("imagenet_vitb16@native", "outline")
FREE = ("imagefree", "geometry")
WEB = ("dinov3_vitl16@native", "outline")
VITB = ("dinov3_vitb16@native", "outline")
FEATURE_SETS = (SAT, IMN, FREE)
OPTIONAL_SETS = (WEB, VITB)
BUDGETS = (1, 2, 4, 8, 16)
N_DRAWS = 20
N_DRAWS_FALLBACK = 10
TIME_LIMIT_H = 12.0
TIMING_EVENT = "libya"
MIN_TEST = 10
WITHIN = 0.05
WITHIN_SECONDARY = 0.02
HELP_MIN = 4
LEVEL = 0.975
READING3_K = 16
PROBE_C = 1.0
MAX_ITER = 5000
SEED = 0
WARM_TOL = 0.001


class LabelBudgetError(RuntimeError):
    pass


def release() -> None:
    """Free memory between large fits and hand it back to the system (glibc keeps freed blocks otherwise)."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def setting_name(s: tuple[str, str]) -> str:
    return f"{s[0]}/{s[1]}"


# ------------------------------------------------------------------------------------------------ draws and probe

def target_tiles(tile_ids) -> np.ndarray:
    """The target's tile ids in sorted order (the population every draw is taken from)."""
    return np.array(sorted({str(t) for t in tile_ids}))


def draw_tiles(tiles: np.ndarray, k: int, d: int) -> list[str]:
    """Draw ``d`` of budget ``k``: k tiles without replacement, generator ``default_rng(1000*k + d)``."""
    if k >= len(tiles):
        raise LabelBudgetError(f"budget {k} needs more than {len(tiles)} tiles")
    rng = np.random.default_rng(1000 * k + d)
    return sorted(str(t) for t in rng.choice(tiles, size=k, replace=False))


@dataclass
class Probe:
    scaler: object
    clf: object
    n_iter: int
    converged: bool
    seconds: float

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(x))[:, 1]


def fit_probe(x: np.ndarray, y: np.ndarray, seed: int = SEED, init: Probe | None = None,
              in_place: bool = False) -> Probe:
    """The v1 probe; with ``init`` the solver starts from that probe's coefficients (same optimum). With
    ``in_place`` the training matrix is standardised in place (memory only; the caller must not reuse it)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=PROBE_C, class_weight="balanced", solver="lbfgs", max_iter=MAX_ITER,
                             random_state=seed, warm_start=init is not None)
    if init is not None:
        clf.coef_ = init.clf.coef_.copy()
        clf.intercept_ = init.clf.intercept_.copy()
    converged = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(scaler.transform(x, copy=not in_place), y)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            converged = False
    return Probe(scaler, clf, int(np.max(clf.n_iter_)), converged, time.time() - t0)


def _metrics(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    return auroc(y, s), average_precision(y, s)


def warm_start_check(n: int = 4000, d: int = 32, seed: int = 0) -> dict:
    """Warm-started and cold-started S2 on a synthetic problem: their AUROCs must agree within ``WARM_TOL``."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    x_src = rng.normal(size=(n, d))
    y_src = (x_src @ w + rng.normal(scale=2, size=n)) > 1.5
    x_t = rng.normal(loc=0.4, size=(400, d))
    y_t = (x_t @ (w + rng.normal(scale=0.7, size=d)) + rng.normal(scale=2, size=400)) > 1.5
    lab = np.arange(400) < 80
    s0 = fit_probe(x_src, y_src)
    xs, ys = np.vstack([x_src, x_t[lab]]), np.r_[y_src, y_t[lab]]
    warm, cold = fit_probe(xs, ys, init=s0), fit_probe(xs, ys)
    a_w, a_c = auroc(y_t[~lab], warm.score(x_t[~lab])), auroc(y_t[~lab], cold.score(x_t[~lab]))
    return {"auroc_warm": a_w, "auroc_cold": a_c, "abs_diff": abs(a_w - a_c), "tol": WARM_TOL,
            "passed": abs(a_w - a_c) <= WARM_TOL, "iter_warm": warm.n_iter, "iter_cold": cold.n_iter}


# ------------------------------------------------------------------------------------------------- one event

def _split(block: pd.DataFrame, target: str, events: EventsConfig, today: date | None):
    folds = {f.held_out: f for f in make_folds(events, today)}
    if target not in folds:
        raise LabelBudgetError(f"{target} is not held out in the locked regime")
    fold = folds[target]
    if fold.phase != "locked":
        raise LabelBudgetError("A9 runs in the locked regime only (labels must be unlocked)")
    present = set(block["event"])
    missing = set(fold.train) - present
    if missing:
        raise LabelBudgetError(f"training events {sorted(missing)} have no features")
    src = block[block["event"].isin(fold.train)]
    tgt = block[block["event"] == target]
    if tgt.empty:
        raise LabelBudgetError(f"no features for {target}")
    if src["damaged"].isna().any() or tgt["damaged"].isna().any():
        raise LabelBudgetError("unlabelled rows in the A9 data")
    return fold, src, tgt


@dataclass
class Arrays:
    """One feature set as a float64 matrix plus the columns A9 needs (built once; the table can be dropped)."""
    x: np.ndarray
    event: np.ndarray
    tile: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


def prepare(block: pd.DataFrame, events: EventsConfig, today: date | None = None) -> Arrays:
    """Features kept as stored (float32); each fit builds its own float64 training matrix (exact cast)."""
    feats = validate_building_features(block, events, today)
    x = np.ascontiguousarray(block[feats].to_numpy(np.float32))
    meta = block[["event", "tile_id", "role", "damaged"]].reset_index(drop=True)
    return Arrays(x, meta["event"].astype(str).to_numpy(), meta["tile_id"].astype(str).to_numpy(),
                  meta["damaged"].to_numpy(), meta)


def run_event(block, setting: tuple[str, str], target: str, events: EventsConfig, *,
              budgets=BUDGETS, n_draws: int = N_DRAWS, today: date | None = None, seed: int = SEED,
              log=lambda s: None) -> tuple[pd.DataFrame, dict]:
    """All draws of one (feature set, target event). ``block`` is a feature table or ``prepare``'s arrays.
    Returns one row per (k, draw) and the S0 record."""
    a = block if isinstance(block, Arrays) else prepare(block, events, today)
    fold, _, _ = _split(a.meta, target, events, today)
    is_src = np.isin(a.event, fold.train)
    is_t = a.event == target
    x_src = a.x[is_src]                       # float32 as stored
    y_src = a.y[is_src].astype(bool)
    x_t = a.x[is_t]
    y_t = a.y[is_t].astype(bool)
    tile_t = a.tile[is_t]
    tiles = target_tiles(tile_t)

    def train(lab=None) -> np.ndarray:        # source rows (+ labelled target rows) as one float64 matrix
        n_lab = 0 if lab is None else int(lab.sum())
        m = np.empty((len(x_src) + n_lab, x_src.shape[1]), np.float64)
        m[:len(x_src)] = x_src
        if n_lab:
            m[len(x_src):] = x_t[lab]
        return m

    s0 = fit_probe(train(), y_src, seed, in_place=True)
    release()
    s0_all = s0.score(x_t.astype(np.float64))
    s0_rec = {"setting": setting_name(setting), "event": target, "role": fold.held_out_role,
              "train_events": "+".join(fold.train), "n_train": len(y_src), "n_target": len(y_t),
              "n_target_tiles": len(tiles), "s0_auroc_all": auroc(y_t, s0_all), "s0_iter": s0.n_iter,
              "s0_converged": s0.converged, "s0_seconds": round(s0.seconds, 2)}
    log(f"{setting_name(setting)} {target}: S0 AUROC {s0_rec['s0_auroc_all']:.4f} ({s0.seconds:.0f} s)")
    rows = []
    for k in budgets:
        for d in range(n_draws):
            drawn = draw_tiles(tiles, k, d)
            lab = np.isin(tile_t, drawn)
            test = ~lab
            yl, yt = y_t[lab], y_t[test]
            r = {"setting": setting_name(setting), "event": target, "role": fold.held_out_role, "k": k, "draw": d,
                 "tiles": "+".join(drawn), "n_labelled": int(lab.sum()), "n_labelled_damaged": int(yl.sum()),
                 "n_test": int(test.sum()), "n_test_damaged": int(yt.sum())}
            r["evaluable"] = bool(yt.sum() >= MIN_TEST and (~yt).sum() >= MIN_TEST)
            r["s1_status"] = r["s2_status"] = "not evaluable"
            for c in ("s0_auroc", "s1_auroc", "s2_auroc", "s0_ap", "s1_ap", "s2_ap", "prevalence"):
                r[c] = np.nan
            if r["evaluable"]:
                xt = x_t[test].astype(np.float64)
                r["prevalence"] = float(yt.mean())
                r["s0_auroc"], r["s0_ap"] = _metrics(yt, s0_all[test])
                if yl.all() or not yl.any():
                    r["s1_status"] = "not fittable"
                else:
                    p1 = fit_probe(x_t[lab].astype(np.float64), yl, seed)
                    r["s1_status"] = "ok" if p1.converged else "not converged"
                    if p1.converged:
                        r["s1_auroc"], r["s1_ap"] = _metrics(yt, p1.score(xt))
                p2 = fit_probe(train(lab), np.r_[y_src, yl], seed, init=s0, in_place=True)
                release()
                r["s2_status"] = "ok" if p2.converged else "not converged"
                r["s2_iter"], r["s2_seconds"] = p2.n_iter, round(p2.seconds, 2)
                if p2.converged:
                    r["s2_auroc"], r["s2_ap"] = _metrics(yt, p2.score(xt))
            rows.append(r)
        log(f"  k={k}: {sum(x['evaluable'] for x in rows if x['k'] == k)}/{n_draws} draws evaluable")
    return pd.DataFrame(rows), s0_rec


# ----------------------------------------------------------------------------------------------- ceilings

def ceilings_from_d3a(d3a: pd.DataFrame) -> dict[tuple[str, str], float]:
    """{(setting, event): within-event AUROC} from the D3a table (task ``damaged``, included rows)."""
    t = d3a[(d3a["task"] == "damaged") & (d3a["included"].astype(bool))]
    return {(f"{e}/{p}", ev): float(a) for e, p, ev, a in zip(t["encoder"], t["pooling"], t["event"],
                                                               t["within_auroc"])}


def imagefree_ceiling(block: pd.DataFrame, events: EventsConfig, today: date | None = None,
                      seed: int = SEED) -> pd.DataFrame:
    """X1: the D3a within-event AUROC for the image-free control, with the D3a code (balanced tile folds, 5 folds,
    at least 10 positives and negatives per test fold, otherwise left out)."""
    from ..planv2.within_event import MIN_PER_FOLD, N_FOLDS, balanced_tile_folds, fold_counts, out_of_fold_scores

    feats = validate_building_features(block, events, today)
    rows = []
    for ev, g in block.groupby("event", sort=True):
        if g["damaged"].isna().any():
            continue
        y = g["damaged"].astype(bool).to_numpy()
        fold = balanced_tile_folds(g["tile_id"].to_numpy(), y, N_FOLDS)
        mp, mn = fold_counts(fold, y)
        r = {"setting": setting_name(FREE), "event": ev, "min_positive_per_fold": mp, "min_negative_per_fold": mn,
             "included": mp >= MIN_PER_FOLD and mn >= MIN_PER_FOLD, "within_auroc": np.nan}
        if r["included"]:
            score, _ = out_of_fold_scores(g[feats].to_numpy(float), y, fold, seed)
            r["within_auroc"] = auroc(y, score)
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- readings

def per_budget(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (setting, event, k): counts, medians and 10th-90th percentiles over the evaluable draws."""
    out = []
    for (s, ev, k), g in rows.groupby(["setting", "event", "k"], sort=True):
        e = g[g["evaluable"]]
        r = {"setting": s, "event": ev, "role": g["role"].iloc[0], "k": k, "n_draws": len(g),
             "n_evaluable": len(e), "s1_fittable": int((e["s1_status"] == "ok").sum()),
             "s1_not_fittable": int((e["s1_status"] == "not fittable").sum()),
             "not_converged": int(((e["s1_status"] == "not converged") | (e["s2_status"] == "not converged")).sum())}
        for c in ("s0_auroc", "s1_auroc", "s2_auroc", "s0_ap", "s1_ap", "s2_ap", "prevalence"):
            v = e[c].dropna()
            r[f"{c}_median"] = float(v.median()) if len(v) else np.nan
            r[f"{c}_p10"] = float(v.quantile(0.1)) if len(v) else np.nan
            r[f"{c}_p90"] = float(v.quantile(0.9)) if len(v) else np.nan
        d20 = (e["s2_auroc"] - e["s0_auroc"]).dropna()
        d21 = (e["s2_auroc"] - e["s1_auroc"]).dropna()
        r["s2_minus_s0_median"] = float(d20.median()) if len(d20) else np.nan
        r["s2_minus_s1_median"] = float(d21.median()) if len(d21) else np.nan
        r["n_s2_minus_s1"] = len(d21)
        out.append(r)
    return pd.DataFrame(out)


def tiles_needed(pb: pd.DataFrame, ceilings: dict, within: float) -> pd.DataFrame:
    """Reading 1: smallest k with median S2 AUROC >= ceiling - within; '> max k' if none; no ceiling reported."""
    out = []
    kmax = int(pb["k"].max())
    for (s, ev), g in pb.groupby(["setting", "event"], sort=True):
        c = ceilings.get((s, ev))
        r = {"setting": s, "event": ev, "role": g["role"].iloc[0], "ceiling": c, "within": within}
        if c is None or not np.isfinite(c):
            r["tiles_needed"] = "no ceiling"
        else:
            ok = g[g["s2_auroc_median"] >= c - within].sort_values("k")
            r["tiles_needed"] = str(int(ok["k"].iloc[0])) if len(ok) else f"> {kmax}"
        out.append(r)
    return pd.DataFrame(out)


def other_events_help(pb: pd.DataFrame, events: EventsConfig) -> pd.DataFrame:
    """Reading 2 over the confirmatory events."""
    conf = set(events.keys_with_role("confirmatory"))
    out = []
    for (s, k), g in pb[pb["event"].isin(conf)].groupby(["setting", "k"], sort=True):
        v = g["s2_minus_s1_median"]
        above, below = int((v > 0).sum()), int((v < 0).sum())
        reading = "helps" if above >= HELP_MIN else "hurts" if below >= HELP_MIN else "mixed"
        out.append({"setting": s, "k": k, "events_with_value": int(v.notna().sum()), "above_0": above,
                    "below_0": below, "reading": reading})
    return pd.DataFrame(out)


def image_matters(pb: pd.DataFrame, events: EventsConfig, k: int = READING3_K) -> pd.DataFrame:
    """Reading 3: S2 at k over the 5 confirmatory events, event-level t-interval and decision table."""
    conf = sorted(events.keys_with_role("confirmatory"))
    sub = pb[(pb["k"] == k) & pb["event"].isin(conf)]
    t = sub.pivot(index="event", columns="setting", values="s2_auroc_median") if len(sub) else pd.DataFrame()
    pairs = [(SAT, IMN), (SAT, FREE), (IMN, FREE)]
    out = []
    for a, b in pairs:
        na, nb = setting_name(a), setting_name(b)
        if na not in t or nb not in t:
            continue
        g = (t[na] - t[nb]).reindex(conf)
        r = {"comparison": f"{na} - {nb}", "k": k, "n_events": int(g.notna().sum()),
             "gains": json.dumps({e: (None if pd.isna(v) else round(float(v), 6)) for e, v in g.items()})}
        if g.notna().sum() == len(conf):
            iv = t_interval(g.to_numpy(float), LEVEL)
            r.update(estimate=iv.estimate, lower=iv.lower, upper=iv.upper, level=LEVEL,
                     verdict=decide_interval(iv).meaning)
        else:
            r.update(estimate=np.nan, lower=np.nan, upper=np.nan, level=LEVEL,
                     verdict="not computed (an event has no median S2 AUROC)")
        out.append(r)
    cols = ["comparison", "k", "n_events", "gains", "estimate", "lower", "upper", "level", "verdict"]
    return pd.DataFrame(out, columns=cols)


def summarise(rows: pd.DataFrame, ceilings: dict, events: EventsConfig) -> dict[str, pd.DataFrame]:
    pb = per_budget(rows)
    return {"per_budget": pb,
            "tiles_needed": pd.concat([tiles_needed(pb, ceilings, WITHIN),
                                       tiles_needed(pb, ceilings, WITHIN_SECONDARY)], ignore_index=True),
            "other_events_help": other_events_help(pb, events),
            "image_matters": image_matters(pb, events),
            "gain_over_source_only": pb[["setting", "event", "role", "k", "s2_minus_s0_median"]]}


# ---------------------------------------------------------------------------------------------- stages

def stage_targets(events: EventsConfig, stage: int) -> list[str]:
    """Stage 1: the development events and Marshall; stage 2: the confirmatory events."""
    if stage == 1:   # the development events and the labelled secondary event(s): Marshall in BRIGHT
        return sorted(events.keys_with_role("development")) + sorted(
            k for k in events.keys_with_role("secondary") if events.events[k].units != "none")
    if stage == 2:
        return sorted(events.keys_with_role("confirmatory"))
    raise LabelBudgetError("stage is 1 or 2")


def check_stage2(stage1_dir: str | Path, commit: str) -> dict:
    """Stage 2 must run from the commit stage 1 ran from (the frozen code)."""
    p = Path(stage1_dir) / "a9_stage_log.json"
    if not p.exists():
        raise LabelBudgetError(f"no stage-1 log at {p}: run stage 1 first")
    log = json.loads(p.read_text(encoding="utf-8"))
    if log.get("stage") != 1 or not log.get("complete"):
        raise LabelBudgetError("stage 1 did not finish")
    if log.get("commit") != commit:
        raise LabelBudgetError(f"stage 1 ran from {log.get('commit')}, this is {commit}: the code changed between "
                               "stages (record a deviation in the addendum §6 first)")
    return log


def project_hours(seconds_s2: float, seconds_s0: float, n_sets_image: int, n_events: int = 11,
                  n_budgets: int = len(BUDGETS), n_draws: int = N_DRAWS) -> float:
    """Projected hours for stages 1 + 2: S2 fits dominate; S0 once per event; S1 and the image-free set are
    small and covered by a 10% margin."""
    s = n_sets_image * n_events * (n_budgets * n_draws * seconds_s2 + seconds_s0)
    return 1.1 * s / 3600


def timing_decision(seconds_s2: float, seconds_s0: float) -> dict:
    """The addendum's timing rule: 20 draws unless the three main sets would take more than 12 h (then 10); the
    two optional encoders only if the projection with them stays under 12 h."""
    main20 = project_hours(seconds_s2, seconds_s0, 2, n_draws=N_DRAWS)
    n_draws = N_DRAWS if main20 <= TIME_LIMIT_H else N_DRAWS_FALLBACK
    with_opt = project_hours(seconds_s2, seconds_s0, 4, n_draws=n_draws)
    return {"seconds_s2": seconds_s2, "seconds_s0": seconds_s0, "projected_hours_main_20_draws": main20,
            "n_draws": n_draws, "projected_hours_with_optional": with_opt,
            "include_optional": with_opt <= TIME_LIMIT_H, "limit_hours": TIME_LIMIT_H}


def run_timing(block: pd.DataFrame, events: EventsConfig, today: date | None = None, seed: int = SEED) -> dict:
    """Timing run on ``TIMING_EVENT`` with one image feature set: S0 once, S2 at k = 1 and k = 16 (2 draws each),
    with the same code path as the A9 fits. Its probes are not reported as A9 results."""
    a = prepare(block, events, today)
    del block
    release()
    fold, _, _ = _split(a.meta, TIMING_EVENT, events, today)
    is_src, is_t = np.isin(a.event, fold.train), a.event == TIMING_EVENT
    x_src, y_src = a.x[is_src], a.y[is_src].astype(bool)
    x_t, y_t, tile_t = a.x[is_t], a.y[is_t].astype(bool), a.tile[is_t]
    tiles = target_tiles(tile_t)

    def train(lab=None):
        n_lab = 0 if lab is None else int(lab.sum())
        m = np.empty((len(x_src) + n_lab, x_src.shape[1]), np.float64)
        m[:len(x_src)] = x_src
        if n_lab:
            m[len(x_src):] = x_t[lab]
        return m

    s0 = fit_probe(train(), y_src, seed, in_place=True)
    release()
    secs = []
    for k in (1, 16):
        for d in range(2):
            lab = np.isin(tile_t, draw_tiles(tiles, k, d))
            secs.append(fit_probe(train(lab), np.r_[y_src, y_t[lab]], seed, init=s0, in_place=True).seconds)
            release()
    return timing_decision(float(np.mean(secs)), s0.seconds)


def run_stage(feature_files: list[str | Path], events: EventsConfig, out_dir: str | Path, *, stage: int,
              settings, n_draws: int, commit: str, budgets=BUDGETS, today: date | None = None,
              log=print) -> dict:
    """Run every (setting, target) of a stage; each finished pair is saved and skipped on a rerun (resume)."""
    from ..run import read_setting

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = stage_targets(events, stage)
    s0_recs = []
    for setting in settings:
        block = read_setting(feature_files, *setting)
        arrays = prepare(block, events, today)
        del block
        release()
        for ev in targets:
            f = out / f"a9_rows_{setting[0].replace('@', '_')}_{setting[1]}_{ev}.csv"
            g = out / f"a9_s0_{setting[0].replace('@', '_')}_{setting[1]}_{ev}.json"
            if f.exists() and g.exists():
                log(f"{setting_name(setting)} {ev}: done earlier, skipped")
                s0_recs.append(json.loads(g.read_text(encoding="utf-8")))
                continue
            rows, s0 = run_event(arrays, setting, ev, events, budgets=budgets, n_draws=n_draws, today=today, log=log)
            rows.assign(status=POST_LOCK, stage=stage).to_csv(f, index=False)
            g.write_text(json.dumps({**s0, "status": POST_LOCK}, indent=1) + "\n", encoding="utf-8")
            s0_recs.append(s0)
            release()
        del arrays
        release()
    stage_log = {"stage": stage, "commit": commit, "targets": targets, "settings": [setting_name(s) for s in settings],
                 "n_draws": n_draws, "budgets": list(budgets), "complete": True, "status": POST_LOCK}
    (out / "a9_stage_log.json").write_text(json.dumps(stage_log, indent=1) + "\n", encoding="utf-8")
    return {"log": stage_log, "s0": pd.DataFrame(s0_recs)}


def read_rows(dirs: list[str | Path]) -> pd.DataFrame:
    parts = [pd.read_csv(p) for d in dirs for p in sorted(Path(d).glob("a9_rows_*.csv"))]
    if not parts:
        raise LabelBudgetError("no A9 rows found")
    return pd.concat(parts, ignore_index=True)


__all__ = ["BUDGETS", "FEATURE_SETS", "OPTIONAL_SETS", "LabelBudgetError", "ceilings_from_d3a", "check_stage2",
           "draw_tiles", "fit_probe", "imagefree_ceiling", "read_rows", "run_event", "run_stage", "run_timing",
           "stage_targets", "summarise", "timing_decision", "warm_start_check"]
