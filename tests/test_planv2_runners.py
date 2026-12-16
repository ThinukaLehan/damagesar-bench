"""Plan v2 runners end to end on synthetic data (what the planv2 notebooks call)."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_planv2_locked_combine import geometry_like
from test_probes import synth

from damagesar_bench.config import EventInfo, EventsConfig
from damagesar_bench.controls.masked import variant_name
from damagesar_bench.locked import run_locked_analysis
from damagesar_bench.planv2 import POST_LOCK
from damagesar_bench.planv2 import runners as R
from damagesar_bench.run import ComparisonSpec, run_benchmark

ROLES = {"c1": "confirmatory", "c2": "confirmatory", "c3": "confirmatory", "d1": "development",
         "d2": "development", "d3": "development", "s1": "secondary"}
TODAY = date(2026, 12, 20)


def cfg():
    ev = {k: EventInfo(k, k, "x", r, "instance") for k, r in ROLES.items()}
    return EventsConfig(freeze_date=date(2026, 11, 22), events=ev)


def write(df, path):
    df.to_parquet(path, index=False)
    return path


def feats(c, enc, pool="outline", signal=1.5, seed=0, roles=None):
    evs = tuple(k for k, r in ROLES.items() if roles is None or r in roles)
    return synth(c, today_locked=False, signal=signal, encoder=enc, pooling=pool, events=evs, n=120, dim=5,
                 seed=seed)


@pytest.fixture(scope="module")
def k01(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("k01")
    c = cfg()
    base = feats(c, R.SAT, seed=1)
    files = [write(base, tmp / "sat.parquet"),
             write(feats(c, R.SAT, "ring10m", 1.0, 2), tmp / "ring.parquet"),
             write(feats(c, R.VITB, signal=1.2, seed=3), tmp / "vitb.parquet"),
             write(feats(c, R.IMN, signal=1.3, seed=4), tmp / "imn.parquet"),
             write(geometry_like(base).assign(encoder="imagefree", pooling="geometry"), tmp / "free.parquet")]
    run_locked_analysis(files, c, tmp / "k01", rq1_encoder="dinov3_vitl16_sat", run_rq2=False, level=0.975,
                        n_boot=100, today=TODAY)
    return c, tmp, files


def test_locked_saved_outputs(k01, tmp_path):
    c, tmp, _ = k01
    r = R.run_locked_saved_outputs(tmp / "k01", tmp_path, dev_fold_scores=[tmp / "k01" / "bench_run" /
                                                                          "fold_scores.parquet"])
    assert r["reproduce"]["match"].all()
    assert r["all_events"]["n_events"] == 7
    for f in ["a4_reproduce_k01_comparisons.csv", "a4_rq1_paired_table.csv", "a4_rq1_leave_one_out.csv",
              "a4_rq1_random_effects.json", "a4_rq1_all_events_gains.csv", "a3_decision_metrics_saved_scores.csv",
              "a3_decision_metrics_summary.csv", "a3_reliability_raw.csv"]:
        assert (tmp_path / f).exists(), f
    assert (pd.read_csv(tmp_path / "a4_rq1_paired_table.csv")["status"] == POST_LOCK).all()
    assert json.loads((tmp_path / "a4_rq1_random_effects.json").read_text())["status"] == POST_LOCK


def test_locked_regime_a2_a3_a7(k01, tmp_path):
    c, tmp, files = k01
    saved = [tmp / "k01" / "bench_run" / "fold_scores.parquet"]
    r = R.run_regime(files, c, tmp_path, regime="locked", today=TODAY, saved_fold_scores=saved,
                     a2_settings=[(R.SAT, "outline"), (R.IMN, "outline")],
                     a7_settings=[(R.SAT, "outline")])
    est = r["nested"]
    assert set(est["event"]) == {"c1", "c2", "c3"} and set(est["encoder"]) == {R.SAT, R.IMN}
    assert all(v is not None and v["max_score_diff"] < 1e-6 for v in r["refit_checks"].values())  # exact refit
    fits = pd.read_csv(tmp_path / f"a2_locked_{R.SAT.replace('@', '_')}_outline_nested_fits.csv")
    assert not fits.apply(lambda x: x["target"] in x["train_events"].split("+"), axis=1).any()
    a7 = r["a7"].set_index("label")
    assert set(a7["strength"]) == {"exploratory"} and (a7["level"] == 0.975).all() and (a7["n_events"] == 3).all()
    assert (tmp_path / "a3_locked_decision_metrics_nested_threshold.csv").exists()
    m = pd.read_csv(tmp_path / "a3_locked_decision_metrics_nested_threshold.csv")
    assert m["src_threshold"].notna().all() and set(m["event"]) == {"c1", "c2", "c3"}


def test_development_regime_keeps_confirmatory_out(tmp_path):
    c = cfg()
    dev = ("development", "secondary")
    base = feats(c, R.VITB, seed=5, roles=dev)
    files = [write(base, tmp_path / "vitb.parquet"),
             write(feats(c, R.IMN, signal=1.2, seed=6, roles=dev), tmp_path / "imn.parquet"),
             write(geometry_like(base), tmp_path / "free.parquet")]
    # saved development scores, as a p03 run would have written them (before the freeze)
    run = run_benchmark(files, [ComparisonSpec((R.VITB, "outline"), (R.IMN, "outline"), "x")],
                        R.development_events_config(c), tmp_path / "p03", today=TODAY, n_boot=50,
                        only_compared=True)
    out = tmp_path / "out"
    r = R.run_regime(files, c, out, regime="development", today=TODAY,
                     saved_fold_scores=[run / "fold_scores.parquet"],
                     a2_settings=[(R.VITB, "outline"), (R.IMN, "outline")], a7_settings=[(R.VITB, "outline")])
    assert set(r["nested"]["event"]) == {"d1", "d2", "d3"}
    assert r["refit_checks"][f"{R.VITB}/outline"]["max_score_diff"] < 1e-6
    g = json.loads((out / "a2_development_c3_gate.json").read_text())
    assert g["setting"] == f"{R.VITB}/outline" and g["n_events"] == 3
    fits = pd.read_csv(out / f"a2_development_{R.VITB.replace('@', '_')}_outline_nested_fits.csv")
    assert not fits["train_events"].str.contains("c").any()
    a7 = r["a7"]
    assert (a7["level"] == 0.95).all() and (a7["n_events"] == 3).all()


def test_refit_check_catches_other_scores(tmp_path):
    c = cfg()
    dev = ("development", "secondary")
    f = feats(c, R.VITB, seed=5, roles=dev)
    files = [write(f, tmp_path / "vitb.parquet")]
    run = run_benchmark(files, [ComparisonSpec((R.VITB, "outline"), (R.VITB, "outline"), "x")],
                        R.development_events_config(c), tmp_path / "p", today=TODAY, n_boot=20)
    s = pd.read_parquet(run / "fold_scores.parquet")
    i = s.index[s["event"] == s["event"].iloc[0]]
    s.loc[i, "score"] = np.random.default_rng(1).permutation(s.loc[i, "score"].to_numpy())
    write(s, tmp_path / "bad.parquet")
    with pytest.raises(R.RunnerError, match="AUROC differs"):
        R.run_regime(files, c, tmp_path / "o", regime="development", today=TODAY,
                     saved_fold_scores=[tmp_path / "bad.parquet"], a2_settings=[(R.VITB, "outline")])


def test_k02_runner(k01, tmp_path):
    c, tmp, files = k01
    web = write(feats(c, R.WEB, signal=1.4, seed=7), tmp_path / "web.parquet")
    r = R.run_k02([files[0], files[2], files[3], web], c, tmp_path, today=TODAY, n_boot=50,
                  k01_event_metrics=tmp / "k01" / "bench_run" / "event_metrics.csv")
    assert r["all_reproduced"]                              # same synthetic features: identical AUROCs
    assert set(r["comparisons"]["strength"]) == {"exploratory"}
    assert r["all_events"]["n_events"] == 7
    assert (tmp_path / "a6_reproduction_vs_k01.csv").exists()


def test_a5_runner(tmp_path):
    c = cfg()
    dev = ("development", "secondary")
    files = []
    base = feats(c, R.VITB, "outline", 1.5, 1, roles=dev)
    files.append(write(base, tmp_path / "o.parquet"))
    for i, pool in enumerate(["ring10m", variant_name(10, "masked1m"), variant_name(10, "masked3m"),
                              variant_name(10, "placebo"), variant_name(10, "placebo_outline")]):
        files.append(write(feats(c, R.VITB, pool, 1.0, 10 + i, roles=dev), tmp_path / f"{i}.parquet"))
    files.append(write(geometry_like(base), tmp_path / "free.parquet"))
    r = R.run_a5(files, c, tmp_path, today=TODAY, n_boot=50)
    comps = r["comparisons"]
    assert len(comps) == 6 and set(comps["strength"]) == {"exploratory"} and (comps["n_events"] == 3).all()
    r2 = R.run_a5(files, c, tmp_path / "no3m", today=TODAY, n_boot=50, include_3m=False)
    assert len(r2["comparisons"]) == 5


def test_gate1_null_from_runs(tmp_path):
    rows = [{"label": "C2 matched vs outline", "gains": json.dumps({"a": 0.01, "b": 0.0, "c": 0.02})}]
    rows += [{"label": f"random shift {k} vs outline", "gains": json.dumps({"a": k / 1000, "b": 0, "c": 0})}
             for k in range(100)]
    p1, p2 = tmp_path / "1.csv", tmp_path / "2.csv"
    pd.DataFrame(rows[:50]).to_csv(p1, index=False)
    pd.DataFrame(rows[50:]).to_csv(p2, index=False)
    g = R.gate1_null_from_runs([p1, p2], 100)
    assert g["r"] == 100 and len(g["null_mean_gains"]) == 100
    assert g["null_threshold_p95"] == pytest.approx(np.quantile([k / 3000 for k in range(100)], 0.95))
    with pytest.raises(R.RunnerError, match="missing"):
        R.gate1_null_from_runs([p1], 100)
