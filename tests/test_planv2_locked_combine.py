"""A4 (tables from saved k01 outputs) and A7 (geometry plus encoder), Plan v2."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import statsmodels.stats.meta_analysis as sm_meta
from test_locked import _cfg
from test_probes import synth

from damagesar_bench.contracts import feature_columns
from damagesar_bench.locked import run_locked_analysis
from damagesar_bench.planv2 import combine as C
from damagesar_bench.planv2 import locked_tables as L
from damagesar_bench.probe.logistic import run_probes
from damagesar_bench.run import ComparisonSpec, run_benchmark

SAT, IMN = ("dinov3_vitl16_sat@native", "outline"), ("imagenet_vitb16@native", "outline")


@pytest.fixture(scope="module")
def k01_like(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("k01")
    cfg = _cfg()
    files = []
    for enc, pool, sig in [("dinov3_vitl16_sat@native", "outline", 2.0), ("dinov3_vitl16_sat@native", "ring10m", 1.0),
                           ("dinov3_vitb16@native", "outline", 1.5), ("imagenet_vitb16@native", "outline", 1.2),
                           ("imagefree", "geometry", 0.3)]:
        df = synth(cfg, today_locked=False, signal=sig, encoder=enc, pooling=pool, events=tuple(cfg.events), n=150,
                   seed=len(enc) + len(pool))
        p = tmp / f"{enc}_{pool}.parquet".replace("@", "_")
        df.to_parquet(p, index=False)
        files.append(p)
    r = run_locked_analysis(files, cfg, tmp / "run", rq1_encoder="dinov3_vitl16_sat", run_rq2=False, level=0.975,
                            n_boot=200)
    return cfg, tmp / "run", r


def test_reproduce_every_saved_comparison(k01_like):
    _, run, _ = k01_like
    fs = pd.read_parquet(run / "bench_run" / "fold_scores.parquet")
    comps = pd.read_csv(run / "bench_run" / "comparisons.csv")
    for label in comps["label"]:
        r = L.reproduce_comparison(fs, comps, label)
        assert r["match"], r


def test_reproduce_detects_a_changed_score(k01_like):
    _, run, _ = k01_like
    fs = pd.read_parquet(run / "bench_run" / "fold_scores.parquet")
    comps = pd.read_csv(run / "bench_run" / "comparisons.csv")
    bad = fs.copy()
    m = (bad["encoder"] == SAT[0]) & (bad["pooling"] == "outline") & (bad["event"] == "e1")
    bad.loc[m, "score"] = 1 - bad.loc[m, "score"]
    assert not L.reproduce_comparison(bad, comps, "RQ1 DINOv3 vs ImageNet (outline)")["match"]


def test_paired_table_leave_one_out_and_random_effects(k01_like):
    _, run, r = k01_like
    pe = pd.read_csv(run / "rq1_per_event.csv")
    sup = json.loads((run / "rq1_supporting.json").read_text())
    t = L.paired_table(pe, sup)
    assert list(t["event"]) == list(pe["event"]) and (t["sign_flip_one_sided_p"] == sup["sign_flip_one_sided_p"]).all()
    g = pe.set_index("event")["diff"]
    loo = L.leave_one_out(g).set_index("left_out")
    for e in g.index:
        assert loo.loc[e, "mean_without"] == pytest.approx(g.drop(e).mean())
    re = L.random_effects(pe, level=0.975)
    se = (pe["boot_upper"] - pe["boot_lower"]) / 3.919927969080108
    res = sm_meta.combine_effects(pe["diff"].to_numpy(), (se ** 2).to_numpy(), method_re="dl", use_t=True,
                                  alpha=0.025)
    assert re["estimate"] == pytest.approx(res.mean_effect_re, rel=1e-9)


def test_all_events_summary(k01_like):
    _, run, _ = k01_like
    fs = pd.read_parquet(run / "bench_run" / "fold_scores.parquet")
    gains, s = L.all_events_summary(fs, SAT, IMN)
    assert s["n_events"] == 6 and s["df"] == 5 and set(gains.index) == set(_cfg().events)
    assert s["estimate"] == pytest.approx(gains.mean())


# ---------------------------------------------------------------- A7

def geometry_like(enc, seed=2, signal=1.0):
    """Image-free-shaped table for the same buildings and labels as ``enc``: four feature columns."""
    rng = np.random.default_rng(seed)
    g = enc.drop(columns=feature_columns(enc)).copy()
    y = g["damaged"].fillna(False).astype(bool).to_numpy()
    for j in range(4):
        g[f"f{j:04d}"] = rng.normal(size=len(g)) + (signal * y if j == 0 else 0)
    return g.assign(encoder="imagefree", pooling="geometry")

def test_with_geometry_appends_the_four_columns_and_probes_run(events_cfg, before_freeze):
    enc = synth(events_cfg, dim=6, encoder="dinov3_vitb16@native", pooling="outline", seed=1)
    geo = geometry_like(enc)
    out = C.with_geometry(enc, geo, events_cfg, before_freeze)
    cols = feature_columns(out)
    assert cols == [f"f{i:04d}" for i in range(10)]
    assert set(out["encoder"]) == {"dinov3_vitb16@native+geometry"} and set(out["pooling"]) == {"outline"}
    k = ["event", "tile_id", "instance_id"]
    a = out.sort_values(k).reset_index(drop=True)
    e = enc.sort_values(k).reset_index(drop=True)
    g = geo.sort_values(k).reset_index(drop=True)
    assert np.array_equal(a[[f"f{i:04d}" for i in range(6)]].to_numpy(), e[feature_columns(e)].to_numpy())
    assert np.array_equal(a[[f"f{i:04d}" for i in range(6, 10)]].to_numpy(), g[feature_columns(g)].to_numpy())
    scores, _ = run_probes(out, events_cfg, before_freeze)
    assert set(scores["encoder"]) == {"dinov3_vitb16@native+geometry"}


def test_with_geometry_refuses_mismatches(events_cfg, before_freeze):
    enc = synth(events_cfg, dim=6, encoder="e", seed=1)
    geo = geometry_like(enc)
    with pytest.raises(C.CombineError, match="different buildings"):
        C.with_geometry(enc.iloc[1:], geo, events_cfg, before_freeze)
    with pytest.raises(C.CombineError, match="image-free"):
        C.with_geometry(enc, geo.assign(encoder="other"), events_cfg, before_freeze)
    flipped = geo.copy()
    i = flipped.index[flipped["damaged"].notna()][0]
    flipped.loc[i, "damaged"] = not bool(flipped.loc[i, "damaged"])
    with pytest.raises(C.CombineError, match="disagree"):
        C.with_geometry(enc, flipped, events_cfg, before_freeze)


def test_combined_setting_goes_through_the_benchmark(tmp_path, events_cfg, before_freeze):
    enc = synth(events_cfg, dim=6, encoder="dinov3_vitb16@native", pooling="outline", seed=1)
    geo = geometry_like(enc, signal=0.5)
    comb = C.with_geometry(enc, geo, events_cfg, before_freeze)
    files = []
    for name, df in (("enc", enc), ("geo", geo), ("comb", comb)):
        p = tmp_path / f"{name}.parquet"
        df.to_parquet(p, index=False)
        files.append(p)
    comps = [ComparisonSpec(("dinov3_vitb16@native+geometry", "outline"), ("imagefree", "geometry"),
                            "encoder + geometry vs geometry", primary=False)]
    out = run_benchmark(files, comps, events_cfg, tmp_path / "run", today=before_freeze, n_boot=100,
                        only_compared=True)
    c = pd.read_csv(out / "comparisons.csv")
    assert c.loc[0, "strength"] == "exploratory"
