import json

import pandas as pd
import pytest

from damagesar_bench.release.results_bundle import (BundleError, build_bundle, check_bundle, find_runs,
                                                     label_columns, strip_labels, write_extras)


def _scores():
    return pd.DataFrame({"event": ["beirut", "beirut"], "tile_id": ["t1", "t2"], "instance_id": [1, 2],
                         "role": ["development"] * 2, "damaged": [1, 0], "score": [0.7, 0.2],
                         "encoder": ["e"] * 2, "pooling": ["outline"] * 2, "train_events": ["congo"] * 2})


def test_label_columns_found():
    cols = ["event", "tile_id", "damaged", "n_damaged", "destroyed", "y", "label", "labels_locked", "score",
            "class", "auroc", "yaw", "px_intact", "n_intact", "n_positive", "nodata_frac", "n_buildings"]
    assert set(label_columns(cols)) == {"damaged", "n_damaged", "destroyed", "y", "label", "class", "px_intact",
                                        "n_intact", "n_positive"}


def test_tile_report_loses_pixel_counts():
    df = pd.DataFrame({"tile_id": ["t1"], "event": ["beirut"], "px_intact": [100], "nodata_frac": [0.0],
                       "ok": [True]})
    out, dropped = strip_labels(df)
    assert dropped == ["px_intact"] and list(out.columns) == ["tile_id", "event", "nodata_frac", "ok"]


def test_strip_labels_building_level():
    out, dropped = strip_labels(_scores())
    assert dropped == ["damaged"]
    assert "damaged" not in out.columns and "score" in out.columns


def test_event_level_table_kept():
    ev = pd.DataFrame({"event": ["beirut"], "n_damaged": [653], "auroc": [0.6]})
    out, dropped = strip_labels(ev)
    assert dropped == [] and list(out.columns) == list(ev.columns)


def _runs(tmp_path):
    root = tmp_path / "runs"
    a = root / "2026-11-22_k01-locked-confirmatory-test" / "bench_run"
    a.mkdir(parents=True)
    _scores().to_parquet(a / "fold_scores.parquet", index=False)
    pd.DataFrame({"event": ["beirut"], "n_damaged": [653], "auroc": [0.6]}).to_csv(a / "event_metrics.csv",
                                                                                   index=False)
    _scores().to_csv(a / "per_building.csv", index=False)
    (a / "features").mkdir()
    _scores().to_parquet(a / "features" / "x.parquet", index=False)
    (root / "2026-12-15_a4-a3-locked-saved-outputs").mkdir()
    (root / "2026-12-16_a4-a3-locked-saved-outputs").mkdir()
    (root / "2026-12-16_a4-a3-locked-saved-outputs" / "note.md").write_text("ok")
    return root


def test_find_runs_takes_latest(tmp_path):
    root = _runs(tmp_path)
    found, missing = find_runs(root, ("a4-a3-locked-saved-outputs", "k01-locked-confirmatory-test", "zz"))
    assert found["a4-a3-locked-saved-outputs"].name.startswith("2026-12-16")
    assert missing == ["zz"]


def test_build_bundle_strips_and_records(tmp_path):
    root = _runs(tmp_path)
    out = tmp_path / "bundle"
    with pytest.raises(BundleError):
        build_bundle(root, out, names=("k01-locked-confirmatory-test", "missing-run"))
    rep = build_bundle(root, out, names=("k01-locked-confirmatory-test", "a4-a3-locked-saved-outputs"))
    s = pd.read_parquet(out / "runs/2026-11-22_k01-locked-confirmatory-test/bench_run/fold_scores.parquet")
    assert "damaged" not in s.columns and len(s) == 2
    c = pd.read_csv(out / "runs/2026-11-22_k01-locked-confirmatory-test/bench_run/per_building.csv")
    assert "damaged" not in c.columns
    em = pd.read_csv(out / "runs/2026-11-22_k01-locked-confirmatory-test/bench_run/event_metrics.csv")
    assert "n_damaged" in em.columns
    assert not (out / "runs/2026-11-22_k01-locked-confirmatory-test/bench_run/features").exists()
    assert any("features" in s for s in rep.skipped)
    write_extras(out, rep, "10.5281/zenodo.25444370", "abc1234")
    m = json.loads((out / "MANIFEST.json").read_text())
    assert m["code_doi"] == "10.5281/zenodo.25444370"
    assert all(len(f["sha256"]) == 64 for f in m["files"])
    assert (out / "join_labels.py").exists() and (out / "README.md").exists()


def test_check_bundle_refuses_labels(tmp_path):
    p = tmp_path / "b" / "x.parquet"
    p.parent.mkdir()
    _scores().to_parquet(p, index=False)
    with pytest.raises(BundleError):
        check_bundle(tmp_path / "b")
