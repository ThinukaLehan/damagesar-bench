"""D3 within-event diagnostic (Plan v2 deviation) on synthetic events whose damage signal is known."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from damagesar_bench import contracts as C
from damagesar_bench.config import EventInfo, EventsConfig
from damagesar_bench.planv2 import POST_LOCK
from damagesar_bench.planv2 import within_event as W
from damagesar_bench.probe.logistic import ProbeError, run_probes

TODAY = date(2026, 12, 20)
# signal on feature 0: + in a, b, d; reversed in c; none in e
SIGNAL = {"a": 2.0, "b": 2.0, "c": -2.0, "d": 2.0, "e": 0.0}
ROLES = {"a": "development", "b": "development", "c": "confirmatory", "d": "confirmatory", "e": "confirmatory"}
ENC, POOL = "dinov3_vitb16@native", "outline"


def cfg(roles=ROLES):
    ev = {k: EventInfo(k, k, "x", r, "instance") for k, r in roles.items()}
    return EventsConfig(freeze_date=date(2026, 11, 22), events=ev)


def world(signal=SIGNAL, n=600, dim=5, seed=0, pos_rate=0.3):
    """Features (one setting) and the building table's damage classes. Event 'a' has every positive destroyed
    (so its destroyed task runs); elsewhere positives alternate damaged / destroyed (too few destroyed)."""
    rng = np.random.default_rng(seed)
    feats, cls = [], []
    for k, (ev, s) in enumerate(signal.items()):
        y = rng.random(n) < pos_rate
        x = rng.normal(0, 1, (n, dim)) + 0.3 * k
        x[:, 0] += s * y
        tile = [f"{ev}-t_{i // 10:08d}" for i in range(n)]
        d = pd.DataFrame({"event": ev, "tile_id": tile, "instance_id": np.arange(n), "role": ROLES[ev],
                          "damaged": pd.array(y, dtype="boolean"), "labels_locked": False, "area_m2": 80.0,
                          "encoder": ENC, "pooling": POOL})
        for j in range(dim):
            d[C.feature_name(j)] = x[:, j]
        feats.append(d)
        dc = np.where(y, np.where(np.arange(n) % 2 == 0, 2, 1), 0) if ev != "a" else np.where(y, 2, 0)
        cls.append(pd.DataFrame({"event": ev, "tile_id": tile, "instance_id": np.arange(n), "damage_class": dc}))
    f = pd.concat(feats, ignore_index=True)
    f["damaged"] = f["damaged"].astype("boolean")
    return f, pd.concat(cls, ignore_index=True)


def repo(tmp_path, with_d3=True):
    (tmp_path / "docs").mkdir(exist_ok=True)
    text = "## 7\n\n" + (W.D3_MARKER + ": within-event diagnostic.**\n" if with_d3 else "D1 only\n")
    (tmp_path / "docs" / "preregistration_v2.md").write_text(text, encoding="utf-8")
    return tmp_path


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("d3")
    c = cfg()
    f, cls = world()
    held, _ = run_probes(f, c, TODAY)                 # every event held out, trained on the other four
    fp, hp = tmp / "feats.parquet", tmp / "held.parquet"
    f.to_parquet(fp, index=False)
    held.to_parquet(hp, index=False)
    return c, f, cls, held, fp, hp, repo(tmp)


def iv(lo, hi):
    return W.Interval((lo + hi) / 2, lo, hi, True)


@pytest.mark.parametrize("within, held, want", [
    ((0.70, 0.90), (0.20, 0.40), "reversed"),
    ((0.70, 0.90), (0.60, 0.80), "transfers"),
    ((0.70, 0.90), (0.40, 0.60), "unclear"),
    ((0.70, 0.90), (0.30, 0.50), "unclear"),          # held-out upper exactly at chance: not below it
    ((0.45, 0.70), (0.20, 0.40), "no within-event signal"),
    ((0.50, 0.70), (0.20, 0.40), "no within-event signal"),   # within lower exactly at chance: not above it
    ((0.20, 0.40), (0.60, 0.80), "no within-event signal"),
])
def test_reading_rules(within, held, want):
    assert W.reading(iv(*within), iv(*held)) == want


def test_every_reading_is_one_of_the_fixed_four():
    rng = np.random.default_rng(1)
    for _ in range(500):
        a, b = np.sort(rng.random(2)), np.sort(rng.random(2))
        assert W.reading(iv(*a), iv(*b)) in W.READINGS


def test_tile_folds_keep_tiles_together_and_stratify():
    rng = np.random.default_rng(2)
    tiles = np.repeat([f"t{i}" for i in range(50)], 20)
    y = rng.random(len(tiles)) < 0.2
    fold = W.tile_folds(tiles, y)
    assert set(np.unique(fold)) == set(range(W.N_FOLDS))
    assert (pd.Series(fold).groupby(tiles).nunique() == 1).all()          # a tile never splits
    share = pd.Series(y).groupby(fold).mean()
    assert share.max() - share.min() < 0.1                                # roughly stratified
    assert (W.tile_folds(tiles, y) == fold).all()                         # reproducible


def test_out_of_fold_scores_never_score_a_row_with_its_own_fold(monkeypatch):
    seen = []

    def fake(x_train, y_train, x_test, seed):
        seen.append((len(x_train), len(x_test)))
        return np.full(len(x_test), 0.5), 7
    monkeypatch.setattr(W, "_fit_predict", fake)
    x = np.zeros((100, 2))
    fold = np.repeat(np.arange(5), 20)
    s, most = W.out_of_fold_scores(x, np.arange(100) % 3 == 0, fold)
    assert most == 7 and not np.isnan(s).any()
    assert seen == [(80, 20)] * 5


def test_end_to_end_reads_the_known_signals(synthetic, tmp_path):
    c, f, cls, held, fp, hp, root = synthetic
    r = W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=root, today=TODAY, n_boot=200)
    t = r["table"].set_index(["event", "task"])
    dmg = t.xs("damaged", level="task")
    assert dmg["included"].all()
    assert dmg.loc["c", "reading"] == "reversed"
    assert dmg.loc["c", "within_auroc"] > 0.8 and dmg.loc["c", "held_auroc"] < 0.2
    assert dmg.loc["e", "reading"] == "no within-event signal"
    assert 0.4 < dmg.loc["e", "within_auroc"] < 0.6
    assert set(dmg.loc[["a", "b", "d"], "reading"]) == {"transfers"}
    # held-out AUROC equals the AUROC of the saved scores (nothing refitted for it)
    from damagesar_bench.stats.metrics import auroc
    hc = held[held["event"] == "c"]
    assert dmg.loc["c", "held_auroc"] == pytest.approx(auroc(hc["damaged"].astype(int), hc["score"]))
    # destroyed task: only 'a' has enough destroyed buildings
    des = t.xs("destroyed", level="task")
    assert des.loc["a", "included"] and not des.loc[["b", "c", "d", "e"], "included"].any()
    assert des.loc["b", "reason"].startswith(f"{int(des.loc['b', 'n_positive'])} destroyed")
    # files, labels
    out = pd.read_csv(tmp_path / "d3_within_event.csv")
    assert (out["status"] == POST_LOCK).all() and out["deviation"].str.startswith("D3").all()
    s = r["summary"]["readings"][f"{ENC}/damaged"]
    assert s["reversed"] == ["c"] and s["no within-event signal"] == ["e"]
    assert (tmp_path / "d3_within_event_summary.json").exists()


def test_refuses_to_run_before_d3_is_recorded(synthetic, tmp_path):
    c, f, cls, held, fp, hp, _ = synthetic
    with pytest.raises(W.WithinEventError, match="D3"):
        W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=repo(tmp_path, False),
                           today=TODAY, n_boot=20)


def test_held_out_scores_must_cover_the_same_buildings(synthetic, tmp_path):
    c, f, cls, held, fp, hp, root = synthetic
    p = tmp_path / "held_short.parquet"
    held.drop(index=held.index[held["event"] == "c"][:1]).to_parquet(p, index=False)
    with pytest.raises(W.WithinEventError, match="same buildings"):
        W.run_within_event([fp], p, cls, c, tmp_path, [(ENC, POOL)], repo_root=root, today=TODAY, n_boot=20)


def test_held_out_probe_must_not_have_trained_on_the_event(synthetic, tmp_path):
    c, f, cls, held, fp, hp, root = synthetic
    p = tmp_path / "held_leaky.parquet"
    h = held.copy()
    h.loc[h["event"] == "c", "train_events"] = "a+b+c+d+e"
    h.to_parquet(p, index=False)
    with pytest.raises(W.WithinEventError, match="trained on the event itself"):
        W.run_within_event([fp], p, cls, c, tmp_path, [(ENC, POOL)], repo_root=root, today=TODAY, n_boot=20)


def test_class_table_must_agree_with_the_labels(synthetic, tmp_path):
    c, f, cls, held, fp, hp, root = synthetic
    bad = cls.copy()
    bad.loc[bad.index[(bad["event"] == "a") & (bad["damage_class"] == 0)][:1], "damage_class"] = 2
    with pytest.raises(W.WithinEventError, match="disagrees"):
        W.run_within_event([fp], hp, bad, c, tmp_path, [(ENC, POOL)], repo_root=root, today=TODAY, n_boot=20)


def test_event_with_too_few_positives_per_fold_is_left_out(tmp_path):
    c = cfg()
    f, cls = world(n=200, pos_rate=0.08, seed=3)       # ~16 positives: fewer than 10 per test fold
    held, _ = run_probes(f, c, TODAY)
    fp, hp = tmp_path / "f.parquet", tmp_path / "h.parquet"
    f.to_parquet(fp, index=False)
    held.to_parquet(hp, index=False)
    r = W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=repo(tmp_path), today=TODAY,
                           n_boot=20)
    dmg = r["table"][r["table"]["task"] == "damaged"]
    assert not dmg["included"].any()
    assert dmg["reason"].str.contains(f"need {W.MIN_PER_FOLD} each").all()
    assert dmg["within_auroc"].isna().all() and (dmg["reading"] == "").all()


def test_probe_that_does_not_converge_is_left_out_not_stopped(synthetic, tmp_path, monkeypatch):
    c, f, cls, held, fp, hp, root = synthetic

    def boom(*a, **k):
        raise ProbeError("probe did not converge in 5000 iterations")
    monkeypatch.setattr(W, "_fit_predict", boom)
    r = W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=root, today=TODAY, n_boot=20)
    t = r["table"]
    ran = t[t["reason"].str.startswith("probe did not converge")]
    assert len(ran) == 6 and not ran["included"].any()               # 5 damaged tasks + 'a' destroyed
    assert any("did not converge" in s for s in r["summary"]["readings"]["left_out"])


# ---------------------------------------------------------------- D3a: balanced tile folds, run tag, comparison

def beirut_like(seed=4):
    """111 tiles; damage in only 13 of them, with very different counts (as in Beirut)."""
    rng = np.random.default_rng(seed)
    tiles, y = [], []
    for k in range(111):
        n = int(rng.integers(80, 300))
        n_pos = int(rng.integers(5, 140)) if k < 13 else 0
        tiles += [f"t{k:03d}"] * n
        y += [True] * min(n_pos, n) + [False] * (n - min(n_pos, n))
    return np.array(tiles), np.array(y)


def test_balanced_tile_folds_spread_positives_and_negatives():
    tiles, y = beirut_like()
    fold = W.balanced_tile_folds(tiles, y)
    assert set(np.unique(fold)) == set(range(W.N_FOLDS))
    assert (pd.Series(fold).groupby(tiles).nunique() == 1).all()          # a tile never splits
    pos_tiles = pd.Series(fold[y]).groupby(tiles[y]).first()
    assert pos_tiles.value_counts().min() >= 2                            # every fold has damaged tiles
    mp, mn = W.fold_counts(fold, y)
    assert mp >= W.MIN_PER_FOLD and mn >= W.MIN_PER_FOLD
    neg = pd.Series(~y).groupby(fold).sum()
    assert neg.max() - neg.min() <= 300                                   # within one tile of each other


def test_balanced_tile_folds_ignore_row_order_and_need_no_seed():
    tiles, y = beirut_like(seed=7)
    fold = W.balanced_tile_folds(tiles, y)
    perm = np.random.default_rng(3).permutation(len(y))
    fold2 = W.balanced_tile_folds(tiles[perm], y[perm])
    a = pd.Series(fold, index=tiles).groupby(level=0).first()
    b = pd.Series(fold2, index=tiles[perm]).groupby(level=0).first()
    assert a.sort_index().equals(b.sort_index())


def test_unknown_fold_rule_is_refused(synthetic, tmp_path):
    c, f, cls, held, fp, hp, root = synthetic
    with pytest.raises(W.WithinEventError, match="unknown fold rule"):
        W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=root, today=TODAY,
                           fold_rule="random")


def test_d3a_needs_its_own_record(synthetic, tmp_path):
    c, f, cls, held, fp, hp, _ = synthetic
    with pytest.raises(W.WithinEventError, match="D3a"):
        W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=repo(tmp_path), today=TODAY,
                           n_boot=20, fold_rule="balanced_tiles")


def repo_d3a(tmp_path):
    root = repo(tmp_path)
    p = root / "docs" / "preregistration_v2.md"
    p.write_text(p.read_text() + W.D3A_MARKER + ": rerun with balanced tile folds.**\n", encoding="utf-8")
    return root


def test_d3a_run_reads_the_known_signals_and_is_labelled(synthetic, tmp_path):
    c, f, cls, held, fp, hp, _ = synthetic
    r = W.run_within_event([fp], hp, cls, c, tmp_path, [(ENC, POOL)], repo_root=repo_d3a(tmp_path), today=TODAY,
                           n_boot=200, fold_rule="balanced_tiles")
    t = r["table"].set_index(["event", "task"]).xs("damaged", level="task")
    assert t.loc["c", "reading"] == "reversed" and t.loc["e", "reading"] == "no within-event signal"
    assert (r["table"]["fold_rule"] == "balanced_tiles").all()
    out = pd.read_csv(tmp_path / "d3a_within_event.csv")
    assert out["deviation"].str.startswith("D3a").all() and (out["status"] == POST_LOCK).all()
    assert r["summary"]["fold_rule"] == "balanced_tiles"
    assert (tmp_path / "d3a_within_event_summary.json").exists()
    assert not (tmp_path / "d3_within_event.csv").exists()                 # the D3 table is not overwritten


def test_compare_runs_counts_changed_readings():
    key = dict(encoder="e", pooling="outline", task="damaged")
    d3 = pd.DataFrame([{**key, "event": "a", "included": True, "reading": "reversed", "within_auroc": .9,
                        "held_auroc": .3},
                       {**key, "event": "b", "included": False, "reading": np.nan, "within_auroc": np.nan,
                        "held_auroc": np.nan},
                       {**key, "event": "c", "included": True, "reading": "unclear", "within_auroc": .8,
                        "held_auroc": .5}])
    d3a = d3.copy()
    d3a.loc[1, ["included", "reading"]] = [True, "reversed"]
    d3a.loc[2, "reading"] = "transfers"
    j = W.compare_runs(d3, d3a).set_index("event")
    assert j.loc["a", "same_reading"] and not j.loc["b", "same_reading"] and not j.loc["c", "same_reading"]
    with pytest.raises(W.WithinEventError, match="same rows"):
        W.compare_runs(d3, d3a.iloc[:2])
