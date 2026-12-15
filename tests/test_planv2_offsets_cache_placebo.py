"""A8 (offset null with 99 tiles, token cache) and A5 (placebo mask), Plan v2."""

import json

import numpy as np
import pandas as pd
import pytest
from test_c2_offsets import sar_from, scene

from damagesar_bench.c2_offsets import null_gains, tile_offset
from damagesar_bench.controls.masked import (building_pixel_mask, mask_tile, masked_name, masked_reader, placebo_mask,
                                             placebo_reader, placebo_seed, variant_name)
from damagesar_bench.encoders.base import Encoder
from damagesar_bench.planv2 import offsets_null as ON
from damagesar_bench.planv2.token_cache import CachedEncoder
from damagesar_bench.pooling.footprint import TileGeometry


def event_tiles(n_tiles=12, size=128, seed=0, shift=(6, -4)):
    """Building table and SAR for one event: each tile's SAR is its footprints shifted by ``shift`` px."""
    rows, sar = [], {}
    for k in range(n_tiles):
        t = f"ev-x_{k:08d}"
        polys = scene(seed=seed + k, n=12, size=size)
        sar[t] = sar_from(polys, *shift, size=size, seed=seed + 100 + k).astype(np.float32)
        for i, p in enumerate(polys):
            rows.append({"event": "ev", "tile_id": t, "instance_id": i, "segmentation_px": json.dumps(p),
                         "excluded_reason": None})
    geom = TileGeometry(size, size, 0.5, 0.5)
    return pd.DataFrame(rows), (lambda t: (sar[t], geom)), sar


def test_null_gains_equal_the_c2_function():
    b, read, sar = event_tiles()
    off = ON.measure_offsets_null(b, read, ["ev"], n_null=99, max_shift_m=12, factor=4)
    assert len(off) == 12 and (off["n_null"] == 11).all()                 # fewer than 100 others: all used
    # Recompute one tile's null with the v1 function and the same draw.
    rng = np.random.default_rng(0)
    tiles = sorted(b["tile_id"].unique())
    first = tiles[0]
    others = [o for o in tiles if o != first]
    pick = rng.choice(others, size=len(others), replace=False)
    polys = [json.loads(s) for s in b.loc[b["tile_id"] == first, "segmentation_px"]]
    ref = null_gains(polys, [sar[o] for o in pick], 0.5, 0.5, 4, 12)
    r = off.set_index("tile_id").loc[first]
    assert r["null_gain_max"] == pytest.approx(max(ref), abs=1e-9)
    assert r["null_gain_p95"] == pytest.approx(np.quantile(ref, 0.95), abs=1e-9)
    t = tile_offset(first, polys, sar[first], 0.5, 0.5, 4, 12)
    assert r["gain_z"] == pytest.approx(t.gain_z) and r["peak_z"] == pytest.approx(t.peak_z)
    assert r["null_rank_p"] == pytest.approx((1 + np.sum(np.array(ref) >= t.gain_z)) / (1 + len(ref)))


def test_null_rules_and_summary():
    b, read, _ = event_tiles(shift=(16, -12))
    off = ON.measure_offsets_null(b, read, ["ev"], n_null=5, max_shift_m=12)
    assert (off["n_null"] == 5).all()
    assert (off["beats_null_max"] <= off["beats_null_p95"]).all()      # beating the max implies beating the p95
    assert off["clear"].all() and off["beats_null_p95"].mean() > 0.5      # a real, shared offset
    s = ON.null_summary(off).iloc[0]
    assert s["tiles"] == 12 and s["share_clear_and_p95"] == pytest.approx((off["clear"] & off["beats_null_p95"]).mean())
    picks = ON.overlay_tiles(off)
    assert 1 <= len(picks) <= 3 and picks["tile_id"].is_unique


def test_subset_for_the_pilot_and_determinism():
    b, read, _ = event_tiles()
    tiles = sorted(b["tile_id"].unique())[:3]
    a = ON.measure_offsets_null(b, read, ["ev"], n_null=4, max_shift_m=12, tiles={"ev": tiles})
    c = ON.measure_offsets_null(b, read, ["ev"], n_null=4, max_shift_m=12, tiles={"ev": tiles})
    assert list(a["tile_id"]) == tiles and a.equals(c)


# ---------------------------------------------------------------- token cache

class CountingEncoder(Encoder):
    name, patch_px, dim = "count", 4, 3

    def __init__(self):
        self.calls = 0

    def _encode(self, image):
        self.calls += 1
        h, w = image.shape
        g = image.reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
        return np.stack([g, g * 2, g ** 2], axis=-1)


def test_cached_encoder_encodes_each_image_once(tmp_path):
    enc = CountingEncoder()
    c = CachedEncoder(enc, tmp_path)
    rng = np.random.default_rng(0)
    a, b = rng.random((16, 16)).astype(np.float32), rng.random((16, 16)).astype(np.float32)
    ta = c.encode(a)
    assert np.array_equal(c.encode(a), ta) and np.array_equal(ta, enc.encode(a))
    c.encode(b)
    assert (c.hits, c.misses) == (1, 2) and enc.calls == 3            # 2 misses + the direct call above
    c2 = CachedEncoder(CountingEncoder(), tmp_path)                    # a new session re-uses the disk cache
    assert np.array_equal(c2.encode(a), ta) and c2.inner.calls == 0
    assert (c.name, c.patch_px, c.dim) == ("count", 4, 3)


# ---------------------------------------------------------------- placebo (A5)

G = TileGeometry(64, 64, 0.5, 0.5)


def square(x0, y0, x1, y1):
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def tbl(*polys, tile="t1"):
    return pd.DataFrame({"tile_id": [tile] * len(polys), "segmentation_px": [json.dumps(p) for p in polys]})


def test_variant_names():
    assert variant_name(10, "masked1m") == masked_name(10) == "ring10m_masked"
    assert variant_name(10, "masked3m") == "ring10m_masked3m"
    assert variant_name(10, "placebo") == "ring10m_placebo" and variant_name(10, "placebo_outline") == "outline_placebo"
    with pytest.raises(ValueError):
        variant_name(10, "x")


def test_placebo_mask_keeps_the_area_and_avoids_the_buildings():
    m = np.zeros((64, 64), bool)
    m[10:20, 10:20] = True
    protect = np.zeros((64, 64), bool)
    protect[0:30, 0:30] = True
    moved, rep = placebo_mask(m, protect, seed=placebo_seed("t1"), n_draws=50)
    assert moved.sum() == m.sum() == rep["mask_px"]
    assert rep["overlap_px"] == int((moved & protect).sum()) == 0
    again, rep2 = placebo_mask(m, protect, seed=placebo_seed("t1"), n_draws=50)
    assert np.array_equal(moved, again) and rep == rep2                 # deterministic per tile
    assert placebo_seed("t1") != placebo_seed("t2")
    empty, r0 = placebo_mask(np.zeros((8, 8), bool), np.zeros((8, 8), bool), seed=1)
    assert not empty.any() and r0["mask_px"] == 0


def test_placebo_mask_picks_the_least_overlap_of_the_draws():
    rng = np.random.default_rng(0)
    m = rng.random((32, 32)) > 0.9
    protect = rng.random((32, 32)) > 0.5
    _, rep = placebo_mask(m, protect, seed=3, n_draws=20)
    r = np.random.default_rng(3)
    ovs, drawn = [], 0
    while drawn < 20:
        dy, dx = int(r.integers(0, 32)), int(r.integers(0, 32))
        if dy == 0 and dx == 0:
            continue
        drawn += 1
        ovs.append(int((np.roll(m, (dy, dx), axis=(0, 1)) & protect).sum()))
    assert rep["overlap_px"] == min(ovs)


def test_placebo_reader_masks_elsewhere_with_the_same_pixel_count():
    img = np.full((64, 64), 0.3, dtype=np.float32)
    img[10:16, 10:16] = 1.0                                              # the building is bright
    b = tbl(square(10, 10, 16, 16))
    report = {}
    read = placebo_reader(lambda t: (img.copy(), G), b, dilate_m=1.0, ring_m=10.0, report=report)
    out, _ = read("t1")
    assert np.allclose(out[10:16, 10:16], 1.0)                           # the building is left alone
    mask = building_pixel_mask(b, G, 1.0)
    assert report["t1"]["mask_px"] == int(mask.sum()) and report["t1"]["overlap_px"] == 0
    masked, _ = masked_reader(lambda t: (img.copy(), G), b, dilate_m=1.0)("t1")
    assert np.allclose(masked[10:16, 10:16], 0.3)                         # masked condition removes it
    assert np.array_equal(out, mask_tile(img, np.roll(mask, (report["t1"]["dy_px"], report["t1"]["dx_px"]),
                                                       axis=(0, 1))))
    assert read("other")[0] is not None                                  # tile without buildings: unchanged
