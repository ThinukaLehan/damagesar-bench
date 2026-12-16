"""Plan v2 guard (prereg-v2 tag) and A1 ledger assertions."""

import dataclasses
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_freeze import GOOD, git
from test_imagefree import bld, table
from test_probes import synth

from damagesar_bench.freeze import FreezeError
from damagesar_bench.planv2 import ledger as LG
from damagesar_bench.planv2.guard import PlanV2Error, check_plan_v2, read_v2_fields
from damagesar_bench.run import ComparisonSpec, run_benchmark

V2 = "v2_date: 2026-12-17\nv2_tag: prereg-v2\nv2_doi: 10.5281/zenodo.7654321\n"


def repo(tmp_path, v2=V2, tag_v1=True, tag_v2=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    git(tmp_path, "init", "-q")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "FREEZE.md").write_text(GOOD)
    (tmp_path / "x").write_text("x")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v1")
    if tag_v1:
        git(tmp_path, "tag", "prereg-freeze")
    (tmp_path / "docs" / "FREEZE.md").write_text(GOOD + v2)
    (tmp_path / "docs" / "preregistration_v2.md").write_text("plan v2")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v2")
    if tag_v2:
        git(tmp_path, "tag", "prereg-v2")
    return tmp_path


@pytest.fixture
def ev(events_cfg):
    return dataclasses.replace(events_cfg, freeze_date=date(2026, 11, 25))


def test_plan_v2_passes_when_deposited_and_tagged(tmp_path, ev):
    r = check_plan_v2(repo(tmp_path), ev, today=date(2026, 12, 18))
    assert (r.date, r.tag, r.doi) == (date(2026, 12, 17), "prereg-v2", "10.5281/zenodo.7654321")
    assert r.v1.tag == "prereg-freeze"


def test_plan_v2_refusals(tmp_path, ev):
    with pytest.raises(PlanV2Error, match="missing"):
        check_plan_v2(repo(tmp_path / "a", v2=""), ev, today=date(2026, 12, 18))
    with pytest.raises(PlanV2Error, match="not a DOI"):
        check_plan_v2(repo(tmp_path / "b", v2=V2.replace("10.5281/zenodo.7654321", "TBD")), ev,
                      today=date(2026, 12, 18))
    with pytest.raises(PlanV2Error, match="not found"):
        check_plan_v2(repo(tmp_path / "c", tag_v2=False), ev, today=date(2026, 12, 18))
    with pytest.raises(PlanV2Error, match="before the Plan v2 date"):
        check_plan_v2(repo(tmp_path / "d"), ev, today=date(2026, 12, 16))
    with pytest.raises(FreezeError):                         # the v1 check still applies
        check_plan_v2(repo(tmp_path / "e", tag_v1=False), ev, today=date(2026, 12, 18))
    with pytest.raises(PlanV2Error, match="differ"):
        check_plan_v2(repo(tmp_path / "f", v2=V2.replace("prereg-v2", "prereg-freeze")), ev,
                      today=date(2026, 12, 18))


def test_v2_tag_must_contain_v1_tag(tmp_path, ev):
    # v2 tag placed on a commit that does not contain the v1 tag: refused
    git(tmp_path, "init", "-q")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "FREEZE.md").write_text(GOOD + V2)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "base")
    git(tmp_path, "tag", "prereg-v2")
    (tmp_path / "y").write_text("y")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "later")
    git(tmp_path, "tag", "prereg-freeze")
    with pytest.raises(PlanV2Error, match="does not contain"):
        check_plan_v2(tmp_path, ev, today=date(2026, 12, 18))


def test_v2_tag_must_be_in_this_commits_history(tmp_path, ev):
    r = repo(tmp_path, tag_v2=False)
    git(r, "checkout", "-qb", "side")
    (r / "z").write_text("z")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "side")
    git(r, "tag", "prereg-v2")
    git(r, "checkout", "-q", "-")
    with pytest.raises(PlanV2Error, match="not an ancestor"):
        check_plan_v2(r, ev, today=date(2026, 12, 18))


def test_read_v2_fields_errors(tmp_path):
    with pytest.raises(PlanV2Error, match="no freeze record"):
        read_v2_fields(tmp_path / "none.md")
    p = tmp_path / "F.md"
    p.write_text(GOOD + V2.replace("2026-12-17", "2026-17-12"))
    with pytest.raises(PlanV2Error, match="YYYY-MM-DD"):
        read_v2_fields(p)


# ---------------------------------------------------------------- A1

@pytest.fixture
def dev_run(tmp_path, events_cfg, before_freeze):
    feats = synth(events_cfg, encoder="enc@native", pooling="outline", seed=3)
    p = tmp_path / "f.parquet"
    feats.to_parquet(p, index=False)
    out = run_benchmark([p], [ComparisonSpec(("enc@native", "outline"), ("enc@native", "outline"), "self")],
                        events_cfg, tmp_path / "run", today=before_freeze, n_boot=50)
    return feats, out


def test_fold_ledger_rows(dev_run):
    _, out = dev_run
    led = LG.fold_ledger(out, "p00", weights={"enc": "abc"})
    assert set(led["held_out"]) == {"beirut", "hawaii"}
    r = led.set_index("held_out").loc["beirut"]
    assert r["train_events"] == "hawaii+marshall" and r["n_train_events"] == 2 and r["regime"] == "development"
    assert json.loads(r["inputs_sha256"]) and json.loads(r["weights"]) == {"enc": "abc"}
    fs = pd.read_parquet(out / "fold_scores.parquet")
    assert r["n_buildings"] == int((fs["event"] == "beirut").sum())


def test_held_out_in_training_is_caught():
    fs = pd.DataFrame({"encoder": ["e"], "pooling": ["p"], "event": ["a"], "train_events": ["a+b"]})
    with pytest.raises(LG.LedgerError, match="held-out"):
        LG.assert_held_out_not_trained(fs)


def test_buildings_unique():
    b = pd.DataFrame({"event": ["a", "a", "b"], "tile_id": ["a-1", "a-1", "b-1"], "instance_id": [1, 2, 1]})
    LG.assert_buildings_unique(b)
    with pytest.raises(LG.LedgerError, match="duplicate"):
        LG.assert_buildings_unique(pd.concat([b, b.iloc[[0]]]))
    with pytest.raises(LG.LedgerError, match="more than one event"):
        LG.assert_buildings_unique(pd.DataFrame({"event": ["a", "b"], "tile_id": ["t", "t"], "instance_id": [1, 2]}))


def test_tile_overlaps():
    b = pd.DataFrame([
        {"event": "a", "tile_id": "a1", "west": 0.0, "south": 0.0, "east": 1.0, "north": 1.0},
        {"event": "a", "tile_id": "a2", "west": 1.0, "south": 0.0, "east": 2.0, "north": 1.0},
        {"event": "b", "tile_id": "b1", "west": 1.0, "south": 1.0, "east": 2.0, "north": 2.0},   # touches a2 only
        {"event": "c", "tile_id": "c1", "west": 0.5, "south": 0.5, "east": 0.6, "north": 0.6},   # inside a1
    ])
    o = LG.tile_overlaps(b)
    assert o[["tile_a", "tile_b"]].values.tolist() == [["a1", "c1"]]


def test_read_tile_bounds(bright_root):
    t = "beirut-explosion_00000000"
    r = LG.read_tile_bounds(bright_root, [t], {t: "beirut"})
    assert r.loc[0, "west"] < r.loc[0, "east"] and r.loc[0, "south"] < r.loc[0, "north"]
    assert -180 <= r.loc[0, "west"] <= 180 and -90 <= r.loc[0, "south"] <= 90


def test_refit_matches_the_saved_scores(dev_run, events_cfg, before_freeze):
    feats, out = dev_run
    fs = pd.read_parquet(out / "fold_scores.parquet")
    r = LG.assert_refit_matches(feats, fs, events_cfg, "beirut", today=before_freeze)
    assert r["max_score_diff"] < 1e-9 and r["max_auroc_diff"] < 1e-12
    # Solver noise (a small monotone shift of the scores): reported, not refused.
    noisy = fs.copy()
    noisy.loc[noisy["event"] == "beirut", "score"] = noisy.loc[noisy["event"] == "beirut", "score"] * 0.98
    assert LG.assert_refit_matches(feats, noisy, events_cfg, "beirut", today=before_freeze)["max_score_diff"] > 1e-3
    # Different ranking (as if the probe had seen other rows): refused.
    shuffled = fs.copy()
    i = shuffled.index[shuffled["event"] == "beirut"]
    shuffled.loc[i, "score"] = np.random.default_rng(0).permutation(shuffled.loc[i, "score"].to_numpy())
    with pytest.raises(LG.LedgerError, match="AUROC differs"):
        LG.assert_refit_matches(feats, shuffled, events_cfg, "beirut", today=before_freeze)


def test_compare_refit_training_events_must_match():
    base = pd.DataFrame({"event": ["a"] * 4, "tile_id": ["t"] * 4, "instance_id": [1, 2, 3, 4],
                         "damaged": [True, False, True, False], "score": [0.9, 0.1, 0.8, 0.2],
                         "train_events": ["b+c"] * 4})
    LG.compare_refit(base, base.copy(), "x")
    with pytest.raises(LG.LedgerError, match="training events differ"):
        LG.compare_refit(base, base.assign(train_events="b"), "x")
    with pytest.raises(LG.LedgerError, match="matched"):
        LG.compare_refit(base, base.iloc[:3], "x")


def test_imagefree_is_label_free(events_cfg, before_freeze):
    rows = [bld("beirut", "t1", i, 30 * i, 0, damaged=bool(i % 2)) for i in range(6)]
    rows += [bld("hawaii", "t2", i, 0, 25 * i, damaged=bool(i % 3 == 0)) for i in range(6)]
    b = table(rows)
    LG.assert_imagefree_label_free(b, events_cfg, before_freeze)


def test_exclusions_and_timeline():
    b = pd.DataFrame({"event": ["a", "a", "a", "b"], "instance_id": [1, 2, 3, 1],
                      "excluded_reason": [None, "building_nodata", None, "tile_nodata"]})
    t = LG.event_exclusions(b).set_index("event")
    assert t.loc["a", "buildings"] == 3 and t.loc["a", "kept"] == 2 and t.loc["b", "tile_nodata"] == 1
    tl = LG.timeline(date(2026, 12, 17), "10.5281/zenodo.1")
    assert tl.iloc[-1]["date"] == "2026-12-17" and "prereg-v2" in tl.iloc[-1]["event"]
    assert np.all(tl["date"].str.len() >= 10)


def test_fold_ledger_without_manifest_infers_the_regime_and_refuses_other_tables(tmp_path):
    fs = pd.DataFrame({"event": ["haiti", "beirut"], "tile_id": ["h-1", "b-1"], "instance_id": [1, 1],
                       "role": ["confirmatory", "development"], "damaged": [True, False], "encoder": ["e", "e"],
                       "pooling": ["p", "p"], "score": [0.4, 0.6], "train_events": ["beirut", "haiti"]})
    fs.to_parquet(tmp_path / "fold_scores.parquet", index=False)
    assert set(LG.fold_ledger(tmp_path, "b01")["regime"]) == {"locked"}
    fs.drop(columns="train_events").to_parquet(tmp_path / "fold_scores.parquet", index=False)
    with pytest.raises(LG.LedgerError, match="not a fold-scores table"):
        LG.fold_ledger(tmp_path, "x")


def test_code_path_check(tmp_path):
    from damagesar_bench.planv2.guard import assert_code_path_unchanged, changed_lines
    git(tmp_path, "init", "-q")
    d = tmp_path / "src" / "damagesar_bench" / "probe"
    d.mkdir(parents=True)
    (d / "logistic.py").write_text("".join(f"line {i}\n" for i in range(1, 40)))
    (tmp_path / "src" / "damagesar_bench" / "other.py").write_text("x\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "frozen")
    git(tmp_path, "tag", "prereg-freeze")
    assert assert_code_path_unchanged(tmp_path) == {}
    (tmp_path / "src" / "damagesar_bench" / "other.py").write_text("y\n")          # outside the code path: fine
    assert assert_code_path_unchanged(tmp_path) == {}
    txt = (d / "logistic.py").read_text().replace("line 9\n", "line nine\n")      # inside the docstring range
    (d / "logistic.py").write_text(txt)
    assert changed_lines(tmp_path, "prereg-freeze") == {"src/damagesar_bench/probe/logistic.py": [9, 9]}
    assert_code_path_unchanged(tmp_path)
    (d / "logistic.py").write_text(txt.replace("line 30\n", "line thirty\n"))     # outside: refused
    with pytest.raises(PlanV2Error, match="changed since"):
        assert_code_path_unchanged(tmp_path)
    (tmp_path / "src" / "damagesar_bench" / "pooling").mkdir()
    (tmp_path / "src" / "damagesar_bench" / "pooling" / "new.py").write_text("z\n")
    git(tmp_path, "add", "-A")                                                     # a new file is a change too
    (d / "logistic.py").write_text(txt)
    with pytest.raises(PlanV2Error, match="pooling/new.py"):
        assert_code_path_unchanged(tmp_path)


def test_code_path_of_this_repository_matches_the_freeze():
    # The real repository: since prereg-freeze only the E6 docstring line of probe/logistic.py may differ.
    import subprocess
    from pathlib import Path

    from damagesar_bench.planv2.guard import assert_code_path_unchanged
    repo = Path(__file__).resolve().parents[1]
    tags = subprocess.run(["git", "-C", str(repo), "tag"], capture_output=True, text=True).stdout.split()
    if "prereg-freeze" not in tags:
        pytest.skip("prereg-freeze tag not fetched (shallow clone)")
    assert_code_path_unchanged(repo)
