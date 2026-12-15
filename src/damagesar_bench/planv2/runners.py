"""Plan v2 runners: what each notebook in ``notebooks/planv2/`` calls, so the notebooks stay thin and every step is
tested on synthetic data (``tests/test_planv2_runners.py``).

Every runner writes CSV/JSON files into ``out_dir`` and returns a dict of the main tables. Every comparison it makes
is labelled exploratory (``ComparisonSpec.primary = False``) and every output file carries the Plan v2 label.
"""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EventsConfig
from ..contracts import KEYS
from ..encoders.extract import write_features
from ..probe.logistic import run_probes
from ..run import ComparisonSpec, read_setting, run_benchmark
from ..stats.compare import compare
from . import POST_LOCK
from .combine import combined_name, with_geometry
from .decision import decision_metrics, destroyed_only, reliability, summary_over_events
from .locked_tables import all_events_summary, leave_one_out, paired_table, random_effects, reproduce_comparison
from .nested_c3 import gate, nested_c3

SAT = "dinov3_vitl16_sat@native"
WEB = "dinov3_vitl16@native"
IMN = "imagenet_vitb16@native"
VITB = "dinov3_vitb16@native"
FREE = ("imagefree", "geometry")
REPRO_TOL = 0.005


class RunnerError(RuntimeError):
    pass


def _write(df: pd.DataFrame, out: Path, name: str) -> Path:
    p = out / name
    df.assign(status=POST_LOCK).to_csv(p, index=False)
    return p


def _json(obj: dict, out: Path, name: str) -> Path:
    p = out / name
    p.write_text(json.dumps({**obj, "status": POST_LOCK}, indent=1, default=str) + "\n", encoding="utf-8")
    return p


def development_events_config(events: EventsConfig) -> EventsConfig:
    """Development regime whatever today's date: confirmatory labels stay locked, probes train on development +
    secondary events (as in p02-p06)."""
    return replace(events, freeze_date=date(9999, 12, 31))


def _dedupe_scores(parts: list[pd.DataFrame]) -> pd.DataFrame:
    s = pd.concat(parts, ignore_index=True)
    return s.drop_duplicates(["encoder", "pooling", *KEYS]).reset_index(drop=True)


REFIT_ATOL = 1e-3   # identical (about 1e-12) with the same library versions; a newer solver can move scores
                    # slightly, while a leak moves them by far more


def _check_same_scores(saved: pd.DataFrame, new: pd.DataFrame, what: str, atol: float = REFIT_ATOL) -> float:
    m = saved.merge(new, on=["encoder", "pooling", *KEYS], suffixes=("_saved", "_new"), validate="one_to_one")
    if len(m) != len(new):
        raise RunnerError(f"{what}: {len(new) - len(m)} recomputed scores have no saved counterpart")
    d = float(np.max(np.abs(m["score_saved"] - m["score_new"]))) if len(m) else 0.0
    if d > atol:
        raise RunnerError(f"{what}: recomputed ordinary scores differ from the saved ones by {d:.3g}")
    return d


# ---------------------------------------------------------------- A4 + saved-score parts of A3

def run_locked_saved_outputs(k01_dir: str | Path, out_dir: str | Path, *,
                             dev_fold_scores: list[str | Path] = (), rq1: tuple[str, str] = (SAT, "outline"),
                             base: tuple[str, str] = (IMN, "outline"), level: float = 0.975) -> dict:
    """A4 from the saved k01 outputs, and A3 metrics from saved scores (k01 and the development runs)."""
    k01, out = Path(k01_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fs = pd.read_parquet(k01 / "bench_run" / "fold_scores.parquet")
    comps = pd.read_csv(k01 / "bench_run" / "comparisons.csv")
    repro = pd.DataFrame([reproduce_comparison(fs, comps, lab) for lab in comps["label"]])
    _write(repro, out, "a4_reproduce_k01_comparisons.csv")
    pe = pd.read_csv(k01 / "rq1_per_event.csv")
    sup = json.loads((k01 / "rq1_supporting.json").read_text())
    _write(paired_table(pe, sup), out, "a4_rq1_paired_table.csv")
    gains = pe.set_index("event")["diff"]
    _write(leave_one_out(gains), out, "a4_rq1_leave_one_out.csv")
    re = random_effects(pe, level=level)
    _json(re, out, "a4_rq1_random_effects.json")
    g11, s11 = all_events_summary(fs, rq1, base, level=level)
    _write(g11.rename("gain").rename_axis("event").reset_index().assign(
        role=lambda d: d["event"].map(fs.drop_duplicates("event").set_index("event")["role"])), out,
        "a4_rq1_all_events_gains.csv")
    _json({**s11, "note": "descriptive; the RQ1 model was chosen on the development events among these"}, out,
          "a4_rq1_all_events_summary.json")
    a3 = [decision_metrics(fs, run="k01")]
    rel = [reliability(fs, run="k01")]
    if dev_fold_scores:
        dev = _dedupe_scores([pd.read_parquet(p) for p in dev_fold_scores])
        a3.append(decision_metrics(dev, run="development"))
        rel.append(reliability(dev, run="development"))
    a3 = pd.concat(a3, ignore_index=True)
    _write(a3, out, "a3_decision_metrics_saved_scores.csv")
    conf = sorted(fs.loc[fs["role"] == "confirmatory", "event"].unique())
    dev_ev = sorted(fs.loc[fs["role"] == "development", "event"].unique())
    summ = pd.concat([summary_over_events(a3[a3["run"] == "k01"], conf).assign(event_set="confirmatory"),
                      summary_over_events(a3[a3["run"] != "k01"], dev_ev).assign(event_set="development")]
                     if dev_fold_scores else
                     [summary_over_events(a3, conf).assign(event_set="confirmatory")], ignore_index=True)
    _write(summ, out, "a3_decision_metrics_summary.csv")
    _write(pd.concat(rel, ignore_index=True), out, "a3_reliability_raw.csv")
    if not repro["match"].all():
        raise RunnerError(f"k01 comparisons not reproduced: {repro.loc[~repro['match'], 'label'].tolist()}")
    return {"reproduce": repro, "random_effects": re, "all_events": s11, "decision": a3}


# ---------------------------------------------------------------- A2 + A3 + A7, one regime

def _nested_for(files, setting, fold_scores_saved, events, targets, today, out, tag):
    feats = read_setting(files, *setting)
    ordinary, _ = run_probes(feats, events, today)
    check = None
    if fold_scores_saved is not None:
        saved = fold_scores_saved[(fold_scores_saved["encoder"] == setting[0])
                                  & (fold_scores_saved["pooling"] == setting[1])]
        if len(saved):
            check = _check_same_scores(saved, ordinary[ordinary["event"].isin(saved["event"].unique())],
                                       f"{setting[0]}/{setting[1]}")
    res = nested_c3(feats, ordinary, events, targets, today=today)
    name = f"{setting[0].replace('@', '_')}_{setting[1]}"
    _write(res["estimates"], out, f"a2_{tag}_{name}_estimates.csv")
    _write(res["fits"], out, f"a2_{tag}_{name}_nested_fits.csv")
    _write(res["class_means"], out, f"a2_{tag}_{name}_class_means.csv")
    res["source_scores"].to_parquet(out / f"a2_{tag}_{name}_nested_source_scores.parquet", index=False)
    del feats
    gc.collect()
    return res, ordinary, check


def _a7(files, geo_setting, enc_settings, events, today, out, tag, event_set, level, feat_dir):
    geo = read_setting(files, *geo_setting)
    comb_files, comps = [], []
    for s in enc_settings:
        enc = read_setting(files, *s)
        comb = with_geometry(enc, geo, events, today)
        p = write_features(comb, Path(feat_dir) / f"{tag}_{s[0].replace('@', '_')}_{s[1]}_geometry.parquet")
        comb_files.append(p)
        c = (combined_name(s[0]), s[1])
        comps += [ComparisonSpec(c, geo_setting, f"A7 {s[0]} + geometry vs geometry", primary=False),
                  ComparisonSpec(c, s, f"A7 {s[0]} + geometry vs {s[0]}", primary=False)]
        del enc, comb
        gc.collect()
    del geo
    run = run_benchmark([*files, *comb_files], comps, events, out / f"a7_{tag}_bench_run", today=today,
                        level=level, event_set=event_set, only_compared=True)
    return pd.read_csv(run / "comparisons.csv"), comb_files


def run_regime(feature_files: list[str | Path], events: EventsConfig, out_dir: str | Path, *, regime: str,
               today: date | None = None, saved_fold_scores: list[str | Path] = (),
               a2_settings: list[tuple[str, str]] = (), a7_settings: list[tuple[str, str]] = (),
               feature_dir: str | Path | None = None) -> dict:
    """A2, A7 and the nested parts of A3 for one regime ("development" or "locked").

    Development regime: targets = development events, level 95%, event set development; the C3 gate is
    re-evaluated on the first A2 setting. Locked regime: targets = confirmatory events, level 97.5%, event set
    confirmatory. ``saved_fold_scores``: ordinary scores already saved from the same feature files (development:
    the p03/p04 runs; locked: the k02 run); the recomputed ordinary scores must equal them (a refit check, A1).
    A setting without saved scores is not checked (``None`` in ``refit_checks``).
    """
    if regime not in ("development", "locked"):
        raise RunnerError("regime is 'development' or 'locked'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev = development_events_config(events) if regime == "development" else events
    if regime == "locked" and today is not None and today < events.freeze_date:
        raise RunnerError("the locked regime needs a date on or after the freeze")
    role = "development" if regime == "development" else "confirmatory"
    targets = ev.keys_with_role(role)
    level = 0.95 if regime == "development" else 0.975
    saved = _dedupe_scores([pd.read_parquet(p) for p in saved_fold_scores]) if saved_fold_scores else None
    nested_rows, ordinary_parts, checks = [], [], {}
    for s in a2_settings:
        res, ordinary, chk = _nested_for(feature_files, s, saved, ev, targets, today, out, regime)
        nested_rows.append(res["estimates"])
        ordinary_parts.append(ordinary)
        checks[f"{s[0]}/{s[1]}"] = chk
    result: dict = {"refit_checks": checks}
    if nested_rows:
        est = pd.concat(nested_rows, ignore_index=True)
        result["nested"] = est
        if regime == "development":
            first = est[(est["encoder"] == a2_settings[0][0]) & (est["pooling"] == a2_settings[0][1])]
            result["gate"] = gate(first)
            _json({"setting": "/".join(a2_settings[0]), **result["gate"],
                   "per_setting": {f"{e}/{p}": gate(g) for (e, p), g in est.groupby(["encoder", "pooling"])}},
                  out, "a2_development_c3_gate.json")
        ordinary = pd.concat(ordinary_parts, ignore_index=True)
        tgt = ordinary[ordinary["event"].isin(targets)]
        _write(decision_metrics(tgt, nested=est, run=f"{regime}-nested"), out,
               f"a3_{regime}_decision_metrics_nested_threshold.csv")
        _write(reliability(tgt, calibrate=est, run=f"{regime}-nested"), out, f"a3_{regime}_reliability_calibrated.csv")
    _json(checks, out, f"a1_{regime}_refit_checks.json")
    if a7_settings:
        fd = Path(feature_dir) if feature_dir else out / "features"
        fd.mkdir(parents=True, exist_ok=True)
        comps, _ = _a7(feature_files, FREE, a7_settings, ev, today, out, regime, role, level, fd)
        result["a7"] = comps
    return result


def run_destroyed_only(fold_scores: list[str | Path], buildings: pd.DataFrame, out_dir: str | Path,
                       run: str) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = _dedupe_scores([pd.read_parquet(p) for p in fold_scores])
    r = destroyed_only(s, buildings, run=run)
    _write(r, out, f"a3_{run}_destroyed_only.csv")
    return r


# ---------------------------------------------------------------- A6: k02 bench run on the re-extracted features

def k02_comparisons() -> list[ComparisonSpec]:
    return [ComparisonSpec((SAT, "outline"), (WEB, "outline"), "A6 satellite ViT-L vs web ViT-L (outline)",
                           primary=False),
            ComparisonSpec((WEB, "outline"), (IMN, "outline"), "A6 web ViT-L vs ImageNet ViT-B (outline)",
                           primary=False),
            ComparisonSpec((SAT, "outline"), (IMN, "outline"), "check: k01 RQ1 pair on the re-extracted features",
                           primary=False),
            ComparisonSpec((VITB, "outline"), (IMN, "outline"), "check: DINOv3 ViT-B vs ImageNet (re-extracted)",
                           primary=False)]


def run_k02(feature_files: list[str | Path], events: EventsConfig, out_dir: str | Path, *,
            k01_event_metrics: str | Path, today: date | None = None, n_boot: int = 2000,
            level: float = 0.975) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = run_benchmark(feature_files, k02_comparisons(), events, out / "bench_run", today=today, level=level,
                        n_boot=n_boot, event_set="confirmatory", only_compared=True)
    m = pd.read_csv(run / "event_metrics.csv")
    k01 = pd.read_csv(k01_event_metrics)
    j = m.merge(k01, on=["encoder", "pooling", "event"], suffixes=("_k02", "_k01"), how="inner")
    j["diff"] = j["auroc_k02"] - j["auroc_k01"]
    j["within_tol"] = j["diff"].abs() <= REPRO_TOL
    rep = j[["encoder", "pooling", "event", "auroc_k01", "auroc_k02", "diff", "within_tol"]]
    _write(rep, out, "a6_reproduction_vs_k01.csv")
    expected = {(e, p) for e, p in [(SAT, "outline"), (IMN, "outline"), (VITB, "outline")]}
    have = set(zip(rep["encoder"], rep["pooling"]))
    if not expected <= have:
        raise RunnerError(f"reproduction check misses settings {sorted(expected - have)}")
    r = compare(m, (SAT, "outline"), (WEB, "outline"), events=None, level=level)
    s11 = {"n_events": r.interval.n, "events": "+".join(r.gains.index), "estimate": r.interval.estimate,
           "lower": r.interval.lower, "upper": r.interval.upper, "level": level,
           "gains": {k: float(v) for k, v in r.gains.items()},
           "note": "descriptive; satellite vs web ViT-L on every labelled event"}
    _json(s11, out, "a6_sat_vs_web_all_events.json")
    comps = pd.read_csv(run / "comparisons.csv")
    if (comps["strength"] != "exploratory").any():
        raise RunnerError("a Plan v2 comparison was labelled confirmatory")
    return {"bench_run": run, "reproduction": rep, "all_reproduced": bool(rep["within_tol"].all()),
            "comparisons": comps, "all_events": s11}


# ---------------------------------------------------------------- A5: masked + placebo bench run

def a5_comparisons(d: str = VITB) -> list[ComparisonSpec]:
    from ..controls.masked import variant_name
    m1, m3, pl, plo = (variant_name(10, v) for v in ("masked1m", "masked3m", "placebo", "placebo_outline"))
    return [ComparisonSpec((d, "ring10m"), (d, m1), "A5 unmasked ring vs masked ring", primary=False),
            ComparisonSpec((d, pl), (d, m1), "A5 placebo ring vs masked ring", primary=False),
            ComparisonSpec((d, "outline"), (d, m1), "A5 outline vs masked ring", primary=False),
            ComparisonSpec((d, m1), FREE, "A5 masked ring vs image-free", primary=False),
            ComparisonSpec((d, m3), (d, m1), "A5 masked 3 m vs masked 1 m", primary=False),
            ComparisonSpec((d, "outline"), (d, plo), "A5 outline vs placebo outline", primary=False)]


def run_a5(feature_files: list[str | Path], events: EventsConfig, out_dir: str | Path, *, include_3m: bool = True,
           today: date | None = None, n_boot: int = 2000) -> dict:
    out = Path(out_dir)
    comps = [c for c in a5_comparisons() if include_3m or "3 m" not in c.label]
    run = run_benchmark(feature_files, comps, development_events_config(events), out / "a5_bench_run", today=today,
                        level=0.95, n_boot=n_boot, event_set="development", only_compared=True)
    return {"bench_run": run, "comparisons": pd.read_csv(run / "comparisons.csv")}


# ---------------------------------------------------------------- A8: Gate 1 null with R draws

def gate1_null_from_runs(comparison_files: list[str | Path], r: int) -> dict:
    """Gate 1 on C2 and the R random-shift draws, from the comparison tables of the group runs."""
    from ..stats.gates import gate1

    c = pd.concat([pd.read_csv(p) for p in comparison_files], ignore_index=True).drop_duplicates("label")
    c = c.set_index("label")
    gains = json.loads(c.loc["C2 matched vs outline", "gains"])
    null = []
    for k in range(r):
        lab = f"random shift {k} vs outline"
        if lab not in c.index:
            raise RunnerError(f"missing {lab}")
        null.append(float(np.mean(list(json.loads(c.loc[lab, "gains"]).values()))))
    g = gate1(gains, null)
    return {"r": r, "gains_by_event": gains, "mean_gain": g.mean_gain, "n_better": g.n_better,
            "null_mean_gains": null, "null_threshold_p95": g.null_threshold, "mean_ok": g.mean_ok,
            "count_ok": g.count_ok, "null_ok": g.null_ok, "passed_with_this_null": g.passed,
            "note": "Gate 1 verdict of v1 (not passed) is unchanged; this null is exploratory"}
