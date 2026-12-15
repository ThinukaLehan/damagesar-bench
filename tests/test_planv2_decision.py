"""A3: decision metrics from saved scores (Plan v2)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from damagesar_bench.planv2 import decision as D


def scores(events=("a", "b"), n=200, seed=0, enc="enc", pool="outline"):
    rng = np.random.default_rng(seed)
    rows = []
    for ev in events:
        y = rng.random(n) < 0.25
        s = np.clip(0.3 + 0.3 * y + rng.normal(0, 0.2, n), 0.001, 0.999)
        for i in range(n):
            rows.append({"event": ev, "tile_id": f"{ev}-t{i // 10:03d}", "instance_id": i, "role": "development",
                         "damaged": bool(y[i]), "encoder": enc, "pooling": pool, "score": float(s[i]),
                         "train_events": "x"})
    df = pd.DataFrame(rows)
    df["damaged"] = df["damaged"].astype("boolean")
    return df


def test_top_share_by_hand():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0], bool)        # ranked, n = 12 -> k = ceil(1.2) = 2
    assert D.top_share(y) == (2, 0.5, 1 / 3)
    assert D.top_share(np.array([1] + [0] * 9, bool)) == (1, 1.0, 1.0)  # n = 10 -> k = 1 exactly
    with pytest.raises(D.DecisionError):
        D.top_share(np.array([], bool))


def test_ranking_breaks_ties_by_tile_and_instance():
    g = pd.DataFrame({"score": [0.5, 0.5, 0.9], "tile_id": ["b", "a", "c"], "instance_id": [1, 2, 3]})
    assert D.ranked(g)["tile_id"].tolist() == ["c", "a", "b"]


def test_metrics_match_scikit_learn():
    s = scores()
    m = D.decision_metrics(s, run="r").set_index("event")
    for ev, g in s.groupby("event"):
        y, sc = g["damaged"].astype(bool).to_numpy(), g["score"].to_numpy()
        assert m.loc[ev, "auroc"] == pytest.approx(roc_auc_score(y, sc))
        assert m.loc[ev, "ap"] == pytest.approx(average_precision_score(y, sc))
        assert m.loc[ev, "balanced_acc_0_5"] == pytest.approx(balanced_accuracy_score(y, sc >= 0.5))
        assert m.loc[ev, "brier_raw"] == pytest.approx(np.mean((sc - y) ** 2))
        assert m.loc[ev, "prevalence"] == pytest.approx(y.mean()) and m.loc[ev, "n"] == len(g)
        top = g.sort_values("score", ascending=False).head(m.loc[ev, "top_k"])
        assert m.loc[ev, "top10_precision"] == pytest.approx(top["damaged"].astype(bool).mean())
    assert m["src_threshold"].isna().all() and m["brier_calibrated"].isna().all()


def test_nested_threshold_and_calibration_are_used_where_given():
    s = scores()
    nested = pd.DataFrame([{"encoder": "enc", "pooling": "outline", "event": "a", "src_threshold": 0.45,
                            "platt_a": 1.0, "platt_b": 0.0}])
    m = D.decision_metrics(s, nested=nested).set_index("event")
    g = s[s["event"] == "a"]
    y, sc = g["damaged"].astype(bool).to_numpy(), g["score"].to_numpy()
    assert m.loc["a", "balanced_acc_src_threshold"] == pytest.approx(balanced_accuracy_score(y, sc >= 0.45))
    assert m.loc["a", "brier_calibrated"] == pytest.approx(np.mean((sc - y) ** 2))   # a = 1, b = 0: identity
    assert np.isnan(m.loc["b", "balanced_acc_src_threshold"])


def test_summary_over_events():
    m = D.decision_metrics(scores(), run="r")
    t = D.summary_over_events(m)
    assert t.loc[0, "events"] == "a+b"
    assert t.loc[0, "auroc_mean"] == pytest.approx(m["auroc"].mean())
    assert t.loc[0, "auroc_std"] == pytest.approx(m["auroc"].std())


def test_reliability_bins_are_equal_count():
    s = scores(n=205)
    r = D.reliability(s)
    for ev, g in r.groupby("event"):
        assert g["n"].sum() == 205 and g["n"].max() - g["n"].min() <= 1 and len(g) == 10
        assert g.sort_values("bin")["mean_predicted"].is_monotonic_increasing
    cal = pd.DataFrame([{"encoder": "enc", "pooling": "outline", "event": "a", "platt_a": 1.0, "platt_b": 0.0}])
    rc = D.reliability(s, calibrate=cal)
    assert set(rc["event"]) == {"a"} and (rc["output"] == "calibrated").all()


def test_destroyed_only():
    s = scores(n=400)
    rng = np.random.default_rng(1)
    b = s[["event", "tile_id", "instance_id", "damaged"]].copy()
    dam = b["damaged"].astype(bool)
    b["damage_class"] = np.where(dam, np.where(rng.random(len(b)) < 0.5, 2, 1), 0)
    r = D.destroyed_only(s, b, min_destroyed=10, min_intact=10).set_index("event")
    g = s[s["event"] == "a"].merge(b, on=["event", "tile_id", "instance_id"])
    keep = g["damage_class"].isin([0, 2])
    assert r.loc["a", "auroc_destroyed_vs_intact"] == pytest.approx(
        roc_auc_score(g.loc[keep, "damage_class"] == 2, g.loc[keep, "score"]))
    assert r.loc["a", "n_damaged_only_left_out"] == int((g["damage_class"] == 1).sum())
    few = D.destroyed_only(s, b, min_destroyed=10_000)
    assert (~few["included"]).all() and few["auroc_destroyed_vs_intact"].isna().all()
    bad = b.copy()
    bad.loc[bad.index[0], "damage_class"] = 2 if not bad.loc[bad.index[0], "damaged"] else 0
    with pytest.raises(D.DecisionError, match="disagrees"):
        D.destroyed_only(s, bad)
