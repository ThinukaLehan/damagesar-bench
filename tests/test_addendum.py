"""Plan v2 addendum (A9-A11) on synthetic data: guard, label budget, texture locked regime, average precision."""

import dataclasses
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_freeze import GOOD, git

from damagesar_bench import contracts as C
from damagesar_bench.addendum import POST_LOCK
from damagesar_bench.addendum import label_budget as LB
from damagesar_bench.addendum.average_precision import ap_table, run_a11
from damagesar_bench.addendum.guard import AddendumError, check_addendum
from damagesar_bench.addendum.texture_locked import check_keys
from damagesar_bench.config import EventInfo, EventsConfig

V2 = "v2_date: 2026-12-17\nv2_tag: prereg-v2\nv2_doi: 10.5281/zenodo.7654321\n"
ADD = "addendum_date: 2026-12-28\naddendum_tag: prereg-v2-addendum\naddendum_doi: 10.5281/zenodo.7777777\n"
TODAY = date(2026, 12, 29)


# ------------------------------------------------------------------------------------------------ guard

def repo(tmp_path, add=ADD, tag_add=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    git(tmp_path, "init", "-q")
    (tmp_path / "docs").mkdir()
    for text, msg, tag in ((GOOD, "v1", "prereg-freeze"), (GOOD + V2, "v2", "prereg-v2"),
                           (GOOD + V2 + add, "addendum", "prereg-v2-addendum" if tag_add else None)):
        (tmp_path / "docs" / "FREEZE.md").write_text(text)
        (tmp_path / msg).write_text(msg)
        git(tmp_path, "add", "-A")
        git(tmp_path, "commit", "-qm", msg)
        if tag:
            git(tmp_path, "tag", tag)
    return tmp_path


@pytest.fixture
def ev(events_cfg):
    return dataclasses.replace(events_cfg, freeze_date=date(2026, 11, 25))


def test_addendum_guard(tmp_path, ev):
    r = check_addendum(repo(tmp_path / "ok"), ev, today=TODAY)
    assert (r.tag, r.doi, r.plan_v2.tag) == ("prereg-v2-addendum", "10.5281/zenodo.7777777", "prereg-v2")
    with pytest.raises(AddendumError, match="missing"):
        check_addendum(repo(tmp_path / "a", add=""), ev, today=TODAY)
    with pytest.raises(AddendumError, match="not found"):
        check_addendum(repo(tmp_path / "b", tag_add=False), ev, today=TODAY)
    with pytest.raises(AddendumError, match="before the addendum date"):
        check_addendum(repo(tmp_path / "c"), ev, today=date(2026, 12, 27))
    with pytest.raises(AddendumError, match="not a DOI"):
        check_addendum(repo(tmp_path / "d", add=ADD.replace("10.5281/zenodo.7777777", "TBD")), ev, today=TODAY)


def test_real_freeze_record_has_addendum_fields():
    from pathlib import Path

    from damagesar_bench.addendum.guard import read_addendum_fields
    v = read_addendum_fields(Path(__file__).resolve().parents[1] / "docs" / "FREEZE.md")
    assert v == {"addendum_date": "2026-12-28", "addendum_tag": "prereg-v2-addendum",
                 "addendum_doi": "10.5281/zenodo.25726156"}


# ------------------------------------------------------------------------------------------- A9 world

ROLES = {"a": "development", "b": "development", "m": "secondary", "c": "confirmatory", "d": "confirmatory",
         "e": "confirmatory", "f": "confirmatory", "g": "confirmatory", "u": "secondary"}


def cfg():
    evs = {k: EventInfo(k, k, "x", r, "none" if k == "u" else "instance") for k, r in ROLES.items()}
    return EventsConfig(freeze_date=date(2026, 11, 22), events=evs)


def world(enc="dinov3_vitl16_sat@native", pool="outline", n_tiles=30, per_tile=20, dim=4, seed=0):
    """Damage on feature 0 everywhere, plus an event-specific direction on feature 1 (so target labels help)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, ev in enumerate(k for k in ROLES if k != "u"):
        n = n_tiles * per_tile
        tile = np.repeat([f"{ev}-t{j:03d}" for j in range(n_tiles)], per_tile)
        rate = np.repeat(rng.uniform(0, 0.5, n_tiles), per_tile)
        y = rng.random(n) < rate
        x = rng.normal(0, 1, (n, dim))
        x[:, 0] += 1.0 * y
        x[:, 1] += (1.5 if i % 2 else -1.5) * y
        d = pd.DataFrame({"event": ev, "tile_id": tile, "instance_id": np.arange(n), "role": ROLES[ev],
                          "damaged": pd.array(y, dtype="boolean"), "labels_locked": False, "area_m2": 80.0,
                          "encoder": enc, "pooling": pool})
        for j in range(dim):
            d[C.feature_name(j)] = x[:, j]
        parts.append(d)
    f = pd.concat(parts, ignore_index=True)
    f["damaged"] = f["damaged"].astype("boolean")
    return f


def test_draws_are_fixed_and_paired():
    tiles = LB.target_tiles([f"t{j:03d}" for j in range(30)] * 3)
    assert len(tiles) == 30 and list(tiles) == sorted(tiles)
    a, b = LB.draw_tiles(tiles, 4, 7), LB.draw_tiles(tiles, 4, 7)
    assert a == b and len(set(a)) == 4
    assert LB.draw_tiles(tiles, 4, 8) != a
    rng = np.random.default_rng(1000 * 4 + 7)
    assert a == sorted(str(t) for t in rng.choice(tiles, size=4, replace=False))
    with pytest.raises(LB.LabelBudgetError):
        LB.draw_tiles(tiles, 30, 0)


def test_warm_start_matches_cold_start():
    r = LB.warm_start_check()
    assert r["passed"], r


def test_stage_targets():
    c = cfg()
    assert LB.stage_targets(c, 1) == ["a", "b", "m"]
    assert LB.stage_targets(c, 2) == ["c", "d", "e", "f", "g"]


def test_s0_is_the_v1_probe(tmp_path):
    from damagesar_bench.probe.logistic import run_probes
    c, f = cfg(), world()
    rows, s0 = LB.run_event(f, LB.SAT, "c", c, budgets=(2,), n_draws=2, today=TODAY)
    scores, _ = run_probes(f, c, TODAY)
    s = scores[scores["event"] == "c"]
    from damagesar_bench.stats.metrics import auroc
    assert abs(auroc(s["damaged"].astype(int), s["score"]) - s0["s0_auroc_all"]) < 1e-9
    assert s0["train_events"] == "a+b+d+e+f+g+m"            # the unlabelled event never trains


def test_run_event_rows_and_rules():
    c, f = cfg(), world()
    rows, s0 = LB.run_event(f, LB.SAT, "d", c, budgets=(1, 4), n_draws=5, today=TODAY)
    assert len(rows) == 10 and set(rows["k"]) == {1, 4}
    ok = rows[rows["evaluable"]]
    assert (ok["n_labelled"] + ok["n_test"] == 600).all()
    assert ok["s0_auroc"].notna().all() and ok["s2_auroc"].notna().all()
    nf = ok["s1_status"] == "not fittable"
    assert ok.loc[nf, "s1_auroc"].isna().all()
    assert (ok.loc[nf, "n_labelled_damaged"].isin([0]) | (ok.loc[nf, "n_labelled_damaged"] == ok.loc[nf, "n_labelled"])).all()
    # paired: the S0 score of a draw is the S0 probe on exactly that draw's test tiles
    r = ok.iloc[0]
    tgt = f[f["event"] == "d"]
    assert set(r["tiles"].split("+")).isdisjoint(set()) and r["n_test"] == int((~tgt["tile_id"].isin(r["tiles"].split("+"))).sum())


def test_not_evaluable_when_test_too_small():
    c, f = cfg(), world(n_tiles=12, per_tile=3)
    rows, _ = LB.run_event(f, LB.SAT, "c", c, budgets=(8,), n_draws=3, today=TODAY)
    assert (~rows["evaluable"]).any()
    assert rows.loc[~rows["evaluable"], ["s0_auroc", "s1_auroc", "s2_auroc"]].isna().all().all()
    assert (rows.loc[~rows["evaluable"], "s1_status"] == "not evaluable").all()


def test_locked_labels_refused():
    c, f = cfg(), world()
    with pytest.raises(Exception):
        LB.run_event(f, LB.SAT, "c", c, today=date(2026, 11, 1))   # before the freeze: labels locked


@pytest.fixture(scope="module")
def stage_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("a9")
    c = cfg()
    files = []
    for s in (LB.SAT, LB.IMN, LB.FREE):
        p = tmp / f"{s[0].replace('@', '_')}.parquet"
        world(*s, seed=hash(s) % 1000).to_parquet(p, index=False)
        files.append(p)
    out1, out2 = tmp / "s1", tmp / "s2"
    sets = [LB.SAT, LB.IMN, LB.FREE]
    r1 = LB.run_stage(files, c, out1, stage=1, settings=sets, n_draws=3, commit="abc", budgets=(1, 4),
                      today=TODAY, log=lambda s: None)
    LB.check_stage2(out1, "abc")
    r2 = LB.run_stage(files, c, out2, stage=2, settings=sets, n_draws=3, commit="abc", budgets=(1, 4),
                      today=TODAY, log=lambda s: None)
    return c, files, out1, out2, r1, r2


def test_stage_resume_and_freeze(stage_run, tmp_path):
    c, files, out1, out2, r1, r2 = stage_run
    assert json.loads((out1 / "a9_stage_log.json").read_text())["complete"]
    before = {p.name: p.stat().st_mtime for p in out2.glob("a9_rows_*.csv")}
    msgs = []
    LB.run_stage(files, c, out2, stage=2, settings=[LB.SAT], n_draws=3, commit="abc", budgets=(1, 4),
                 today=TODAY, log=msgs.append)
    assert all("skipped" in m for m in msgs)
    assert {p.name: p.stat().st_mtime for p in out2.glob("a9_rows_*.csv")} == before
    with pytest.raises(LB.LabelBudgetError, match="code changed"):
        LB.check_stage2(out1, "def")
    with pytest.raises(LB.LabelBudgetError, match="stage-1 log"):
        LB.check_stage2(tmp_path, "abc")
    rows = LB.read_rows([out1, out2])
    assert (rows["status"] == POST_LOCK).all() and set(rows["stage"]) == {1, 2}


def test_summary_readings(stage_run):
    c, files, out1, out2, r1, r2 = stage_run
    rows = LB.read_rows([out1, out2])
    ceilings = {(LB.setting_name(s), ev): 0.7 for s in (LB.SAT, LB.IMN) for ev in ROLES}
    free = LB.imagefree_ceiling(pd.read_parquet(files[2]), c, TODAY)
    assert set(free["event"]) == {k for k in ROLES if k != "u"}
    ceilings.update({(LB.setting_name(LB.FREE), e): a for e, a in zip(free["event"], free["within_auroc"])})
    S = LB.summarise(rows, ceilings, c)
    pb = S["per_budget"]
    assert set(pb["k"]) == {1, 4} and (pb["n_draws"] == 3).all()
    tn = S["tiles_needed"]
    assert set(tn["within"]) == {LB.WITHIN, LB.WITHIN_SECONDARY}
    assert tn["tiles_needed"].isin(["1", "4", "> 4", "no ceiling"]).all()
    h = S["other_events_help"]
    assert h["reading"].isin(["helps", "hurts", "mixed"]).all()
    assert ((h["above_0"] >= LB.HELP_MIN) == (h["reading"] == "helps")).all()
    im = LB.image_matters(pb, c, k=4)
    assert len(im) == 3 and (im["level"] == LB.LEVEL).all()


def test_tiles_needed_rule():
    pb = pd.DataFrame({"setting": "s", "event": "x", "role": "confirmatory", "k": [1, 2, 4],
                       "s2_auroc_median": [0.60, 0.66, 0.69]})
    t = LB.tiles_needed(pb, {("s", "x"): 0.70}, 0.05)
    assert t["tiles_needed"].iloc[0] == "2"
    t = LB.tiles_needed(pb, {("s", "x"): 0.70}, 0.02)
    assert t["tiles_needed"].iloc[0] == "4"
    t = LB.tiles_needed(pb, {("s", "x"): 0.80}, 0.05)
    assert t["tiles_needed"].iloc[0] == "> 4"
    assert LB.tiles_needed(pb, {}, 0.05)["tiles_needed"].iloc[0] == "no ceiling"


def test_timing_rule():
    d = LB.timing_decision(seconds_s2=5, seconds_s0=30)
    assert d["n_draws"] == 20
    d = LB.timing_decision(seconds_s2=30, seconds_s0=60)       # 2*11*(100*30+60)*1.1/3600 > 12 h
    assert d["n_draws"] == 10
    assert not LB.timing_decision(seconds_s2=15, seconds_s0=60)["include_optional"]


def test_ceilings_from_d3a():
    t = pd.DataFrame({"encoder": ["e1", "e1", "e1"], "pooling": "outline", "event": ["x", "y", "x"],
                      "task": ["damaged", "damaged", "destroyed"], "included": [True, False, True],
                      "within_auroc": [0.8, 0.9, 0.7]})
    assert LB.ceilings_from_d3a(t) == {("e1/outline", "x"): 0.8}


# ----------------------------------------------------------------------------------------- A10 / A11

def test_check_keys():
    t = pd.DataFrame({"event": ["x", "x"], "tile_id": ["1", "2"], "instance_id": [1, 2]})
    b = pd.DataFrame({"event": ["x", "x", "x"], "tile_id": ["1", "2", "3"], "instance_id": [1, 2, 3],
                      "excluded_reason": [None, None, "nodata"]})
    assert check_keys(t, b)["equal"]
    b.loc[2, "excluded_reason"] = None
    k = check_keys(t, b)
    assert not k["equal"] and k["per_event"]["x"]["only_k02"] == 1


def test_average_precision_table(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    y = rng.random(n) < 0.2
    s = y + rng.normal(0, 1, n)
    fs = pd.DataFrame({"event": "x", "role": "confirmatory", "tile_id": np.repeat(np.arange(40), 10),
                       "instance_id": np.arange(n), "damaged": pd.array(y, dtype="boolean"), "score": s,
                       "encoder": "e", "pooling": "p"})
    t = ap_table(fs, n_boot=200)
    r = t.iloc[0]
    assert r["ap_lower"] <= r["ap"] <= r["ap_upper"] and r["ap"] > r["prevalence"]
    assert abs(r["prevalence"] - y.mean()) < 1e-12
    p = tmp_path / "fs.parquet"
    fs.to_parquet(p, index=False)
    out = run_a11({"k02": p}, tmp_path / "o", n_boot=100)
    assert (pd.read_csv(tmp_path / "o" / "a11_average_precision.csv")["status"] == POST_LOCK).all()
    assert out["source"].iloc[0] == "k02"


def test_a10_locked_regime_runner(tmp_path):
    from damagesar_bench.addendum.texture_locked import POOLINGS, run_a10
    from damagesar_bench.baselines.texture import feature_columns
    from damagesar_bench.probe.logistic import run_probes
    c = cfg()
    rng = np.random.default_rng(1)
    base = world(n_tiles=10, per_tile=10)
    tex = base[["event", "tile_id", "instance_id", "role", "damaged"]].copy()
    y = tex["damaged"].astype(bool).to_numpy()
    for p in POOLINGS:
        for j, col in enumerate(feature_columns(p)):
            tex[col] = rng.normal(0, 1, len(tex)) + (0.8 * y if j == 0 else 0)
    enc = pd.concat([run_probes(world(*s, n_tiles=10, per_tile=10), c, TODAY)[0] for s in (LB.SAT, LB.IMN)])
    bt = tex[["event", "tile_id", "instance_id"]].assign(excluded_reason=None)
    R = run_a10(tex, enc, c, tmp_path, buildings=bt, log=lambda s: None)
    assert R["key_check"]["equal"]
    fs = R["fold_scores"]
    assert set(fs["event"]) == {k for k in ROLES if k != "u"}
    assert all(set(t.split("+")) == {k for k in ROLES if k not in ("u", e)}
               for e, t in zip(fs["event"], fs["train_events"]))            # locked regime: the other ten
    assert len(R["comparisons"]) == 4 and (R["comparisons"]["level"] == 0.975).all()
    assert (pd.read_csv(tmp_path / "a10_comparisons.csv")["status"] == POST_LOCK).all()
