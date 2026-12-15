"""A2: nested label-free recalibration (Plan v2, corrects E1)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_probes import synth

from damagesar_bench.config import EventInfo, EventsConfig
from damagesar_bench.contracts import split_events
from damagesar_bench.data.splits import Fold
from damagesar_bench.planv2 import nested_c3 as N
from damagesar_bench.probe.logistic import run_probes
from damagesar_bench.recal.prevalence import estimate_all, estimate_event, platt_apply, platt_fit

ROLES = {"c1": "confirmatory", "c2": "confirmatory", "d1": "development", "d2": "development",
         "d3": "development", "s1": "secondary"}


def cfg(freeze=date(2020, 1, 1)):
    ev = {k: EventInfo(k, k, "x", r, "instance") for k, r in ROLES.items()}
    ev["s2"] = EventInfo("s2", "s2", "x", "secondary", "none")      # no units: never trains, never a source
    return EventsConfig(freeze_date=freeze, events=ev)


def features(c, seed=0, flip=()):
    return synth(c, today_locked=False, signal=1.2, n=150, dim=4, seed=seed, encoder="enc@native",
                 pooling="outline", events=tuple(ROLES), flip=flip)


def ordinary(c, feats):
    s, _ = run_probes(feats, c, date(2026, 12, 20))
    return s


def test_training_pool_and_sources():
    c = cfg()
    f = features(c)
    s = ordinary(c, f)
    assert N.training_pool(s, "c1") == ("c1", "c2", "d1", "d2", "d3", "s1")
    assert N.source_events(c, "c1", N.training_pool(s, "c1")) == ["d1", "d2", "d3", "s1"]
    assert N.source_events(c, "d1", N.training_pool(s, "d1")) == ["d2", "d3", "s1"]
    folds = N.nested_folds("c1", ["d1", "s1"], N.training_pool(s, "c1"), c)
    assert [(x.held_out, x.train) for x in folds] == [("d1", ("c2", "d2", "d3", "s1")),
                                                      ("s1", ("c2", "d1", "d2", "d3"))]


def test_nested_scores_never_come_from_a_probe_trained_on_the_target():
    c = cfg()
    f = features(c)
    s = ordinary(c, f)
    src, fits = N.nested_source_scores(f, c, "c1", N.training_pool(s, "c1"), today=date(2026, 12, 20))
    assert sorted(src["event"].unique()) == ["d1", "d2", "d3", "s1"]
    for t in src["train_events"].unique():
        assert "c1" not in split_events(t)
    for x in fits:
        assert "c1" not in x.train_events and x.held_out not in x.train_events
    # The v1 source scores (the ordinary held-out scores) were trained on the target: that is E1.
    v1_src = s[(s["event"] != "c1") & s["role"].isin(["development", "secondary"])]
    assert v1_src["train_events"].map(lambda t: "c1" in split_events(t)).all()


def test_target_labels_cannot_change_the_nested_source_scores():
    # Flip the damage signal of the target only. The ordinary (v1) source probes train on the target, so their
    # scores move; the nested source probes never see it, so theirs must not move at all.
    c = cfg()
    f, f_flip = features(c), features(c, flip=("c1",))
    today = date(2026, 12, 20)
    pool = N.training_pool(ordinary(c, f), "c1")
    a, _ = N.nested_source_scores(f, c, "c1", pool, today=today)
    b, _ = N.nested_source_scores(f_flip, c, "c1", pool, today=today)
    keys = ["event", "tile_id", "instance_id"]
    m = a.merge(b, on=keys, suffixes=("_a", "_b"))
    assert len(m) == len(a) and np.array_equal(m["score_a"].to_numpy(), m["score_b"].to_numpy())
    oa, ob = ordinary(c, f), ordinary(c, f_flip)
    src = lambda s: s[(s["event"] != "c1") & s["role"].isin(["development", "secondary"])]  # noqa: E731
    mo = src(oa).merge(src(ob), on=keys, suffixes=("_a", "_b"))
    assert np.abs(mo["score_a"] - mo["score_b"]).max() > 1e-3


def test_nested_c3_matches_a_manual_computation():
    c = cfg()
    f = features(c)
    today = date(2026, 12, 20)
    s = ordinary(c, f)
    out = N.nested_c3(f, s, c, ["c1", "c2"], today=today)
    est = out["estimates"].set_index("event")
    for e in ("c1", "c2"):
        pool = N.training_pool(s, e)
        srcs = N.source_events(c, e, pool)
        folds = [Fold(x, c.events[x].role, tuple(t for t in pool if t not in (e, x)), "manual") for x in srcs]
        man, _ = run_probes(f, c, today, folds=folds)
        tgt = s[s["event"] == e]
        r = estimate_event(tgt["score"].to_numpy(), man["score"].to_numpy(), man["damaged"].astype(bool).to_numpy(),
                           e, tgt["damaged"].astype(bool).to_numpy())
        assert est.loc[e, "em"] == pytest.approx(r.em, abs=1e-12)
        assert est.loc[e, "bbse"] == pytest.approx(r.bbse, abs=1e-12)
        assert bool(est.loc[e, "abstain"]) == r.abstain
        assert est.loc[e, "sources"] == "+".join(srcs)
    assert set(out["fits"]["target"]) == {"c1", "c2"}
    assert not out["fits"].apply(lambda r: r["target"] in r["train_events"].split("+"), axis=1).any()
    assert set(out["class_means"]["class"]) == {"damaged", "intact"}


def test_nested_c3_development_regime_stays_out_of_confirmatory_events():
    c = cfg(freeze=date(9999, 12, 31))                     # development regime, as in the development notebooks
    f = features(c)
    f = f[f["role"] != "confirmatory"]
    today = date(2026, 12, 20)
    s, _ = run_probes(f, c, today)
    assert sorted(s["event"].unique()) == ["d1", "d2", "d3"]
    out = N.nested_c3(f, s, c, ["d1", "d2", "d3"], today=today)
    assert set(out["estimates"]["event"]) == {"d1", "d2", "d3"}
    for t in out["fits"]["train_events"]:
        assert not set(t.split("+")) & {"c1", "c2"}
    g = N.gate(out["estimates"])
    assert g["n_events"] == 3 and isinstance(g["passed"], bool)


def test_youden_threshold_matches_brute_force():
    rng = np.random.default_rng(4)
    for _ in range(20):
        y = rng.random(60) < 0.4
        s = np.round(rng.random(60) + 0.3 * y, 2)          # ties on purpose
        thr, tpr, fpr = N.youden_threshold(s, y)
        cands = np.unique(s)
        j = [(s[y] >= t).mean() - (s[~y] >= t).mean() for t in cands]
        best = cands[np.flatnonzero(np.isclose(j, max(j), atol=1e-12))].min()
        assert thr == best
        assert tpr == pytest.approx((s[y] >= thr).mean()) and fpr == pytest.approx((s[~y] >= thr).mean())
    with pytest.raises(N.NestedError):
        N.youden_threshold(np.array([0.1, 0.2]), np.array([True, True]))


def test_extras_soft_bbse_by_hand():
    rng = np.random.default_rng(5)
    y_s = rng.random(4000) < 0.3
    s_s = 1 / (1 + np.exp(-(np.where(y_s, 1.5, -1.5) + rng.normal(size=4000))))
    y_t = rng.random(3000) < 0.1
    s_t = 1 / (1 + np.exp(-(np.where(y_t, 1.5, -1.5) + rng.normal(size=3000))))
    x = N.extras(s_t, s_s, y_s, y_t)
    a, b = platt_fit(s_s, y_s)
    p_s, p_t = platt_apply(s_s, a, b), platt_apply(s_t, a, b)
    m1, m0, q = p_s[y_s].mean(), p_s[~y_s].mean(), p_t.mean()
    assert x["soft_bbse"] == pytest.approx(np.clip((q - m0) / (m1 - m0), 0, 1))
    assert x["soft_abstain"] == (not (m1 - m0) >= 0.2)
    assert abs(x["soft_bbse"] - y_t.mean()) < 0.05          # informative source: close to the truth
    assert x["bbse_src_threshold"] == pytest.approx(
        np.clip(((s_t >= x["src_threshold"]).mean() - x["src_threshold_fpr"])
                / (x["src_threshold_tpr"] - x["src_threshold_fpr"]), 0, 1))


def test_v1_estimate_all_is_unchanged_by_plan_v2():
    # Plan v2 adds a module; the v1 function used by k01 must still behave as frozen (sources = held-out scores
    # of development + secondary events, as they came from the ordinary probes).
    c = cfg()
    s = ordinary(c, features(c))
    r = estimate_all(s, "enc@native", "outline")
    assert set(r["event"]) == set(ROLES)


def test_errors():
    c = cfg()
    f = features(c)
    s = ordinary(c, f)
    bad = s.copy()
    bad.loc[bad["event"] == "c1", "train_events"] = "c1+d1"
    with pytest.raises(N.NestedError, match="trained on it"):
        N.training_pool(bad, "c1")
    with pytest.raises(N.NestedError, match="one"):
        N.nested_c3(pd.concat([f, f.assign(pooling="ring10m")]), s, c, ["c1"])
    with pytest.raises(N.NestedError, match="itself"):
        from damagesar_bench.probe.logistic import ProbeFit
        N.assert_nested([ProbeFit("d1", ("d1", "d2"), 10, 3, 5)], "c1")
