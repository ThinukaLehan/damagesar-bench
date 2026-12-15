"""A8 (Plan v2): the footprint-to-SAR offset with a 99-tile permutation null.

The offset of each tile is measured exactly as in c07 (``c2_offsets.tile_offset``: cross-correlation of the
rasterised footprints with the SAR image at 1/4 resolution within +-40 m). The null repeats it with the same
footprints against the SAR of **99 other tiles of the same event** (all of them when the event has fewer than 100
tiles; tiles of another size are skipped, as in c07), drawn with ``numpy.random.default_rng(seed)`` per event.

* ``clear``: ``peak_z >= 3`` (as in v1);
* ``beats_null_p95``: the tile's ``gain_z`` exceeds the 95th percentile of its null gains (Plan v2 rule);
* ``beats_null_max``: it exceeds all of them (the v1 rule, reported for comparison);
* ``null_rank_p``: (1 + number of null gains >= the tile's gain) / (1 + number of null tiles).

The down-sampled SAR, validity mask and footprint masks are computed once per tile and re-used for every null
comparison; ``tests/test_planv2_offsets.py`` checks that the gains equal ``c2_offsets.null_gains``.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ..c2_offsets import (OffsetError, _scores, block_mean, correlation_surface, footprint_mask, mean_resultant_length,
                          tile_offset)

N_NULL = 99
QUANTILE = 0.95
PEAK_Z_MIN = 3.0


def _prepared_sar(sar: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    return block_mean(sar, factor), block_mean((sar > 0).astype(np.float32), factor) >= 0.5


def _gain(mask_ds: np.ndarray, s_ds: np.ndarray, valid_ds: np.ndarray, max_shift: int) -> float:
    return _scores(correlation_surface(mask_ds, s_ds, valid_ds, max_shift), max_shift)[3]


def measure_offsets_null(buildings: pd.DataFrame, read_tile, events: list[str], *, factor: int = 4,
                         max_shift_m: float = 40.0, n_null: int = N_NULL, quantile: float = QUANTILE,
                         seed: int = 0, tiles: dict[str, list[str]] | None = None,
                         log=lambda s: None) -> pd.DataFrame:
    """One row per tile with kept buildings. ``tiles``: optional subset of tiles to measure per event (for the
    runtime pilot); null tiles are still drawn from all of the event's tiles."""
    b = buildings[buildings["event"].isin(events) & buildings["excluded_reason"].isna()]
    if b.empty:
        raise OffsetError(f"no kept buildings in {events}")
    rows = []
    for ev, ge in b.groupby("event", sort=True):
        rng = np.random.default_rng(seed)
        all_tiles = sorted(ge["tile_id"].unique())
        todo = all_tiles if tiles is None else [t for t in all_tiles if t in set(tiles.get(ev, []))]
        sar_ds: dict[str, tuple] = {}

        def prepared(t):
            if t not in sar_ds:
                sar, geom = read_tile(t)
                sar_ds[t] = (sar.shape, geom, *_prepared_sar(sar, factor))
            return sar_ds[t]

        for t in todo:
            polys = [json.loads(s) for s in ge.loc[ge["tile_id"] == t, "segmentation_px"]]
            sar, geom = read_tile(t)
            try:
                off = tile_offset(t, polys, sar, geom.px_y_m, geom.px_x_m, factor, max_shift_m)
            except OffsetError as ex:
                log(f"skip {t}: {ex}")
                continue
            h, w = sar.shape
            mask_ds = block_mean(footprint_mask(polys, h, w).astype(np.float32), factor)
            step = factor * min(geom.px_y_m, geom.px_x_m)
            max_shift = max(1, int(math.ceil(max_shift_m / step)))
            others = [o for o in all_tiles if o != t]
            k = min(n_null, len(others))
            pick = list(rng.choice(others, size=k, replace=False)) if others else []
            gains = []
            for o in pick:
                shape, _, s_ds, v_ds = prepared(o)
                if shape != sar.shape:
                    continue
                gains.append(_gain(mask_ds, s_ds, v_ds, max_shift))
            g = np.asarray(gains, dtype=float)
            thr = float(np.quantile(g, quantile)) if g.size else float("nan")
            rows.append({"event": ev, "tile_id": t, "n_buildings": off.n_buildings, "dy_m": off.dy_m,
                         "dx_m": off.dx_m, "magnitude_m": off.magnitude_m, "angle_deg": off.angle_deg,
                         "peak_z": off.peak_z, "gain_z": off.gain_z, "n_null": int(g.size),
                         "null_gain_p95": thr, "null_gain_max": float(g.max()) if g.size else float("nan"),
                         "clear": bool(off.peak_z >= PEAK_Z_MIN),
                         "beats_null_p95": bool(g.size) and off.gain_z > thr,
                         "beats_null_max": bool(g.size) and off.gain_z > float(g.max()),
                         "null_rank_p": float((1 + np.sum(g >= off.gain_z)) / (1 + g.size)) if g.size
                         else float("nan")})
        log(f"{ev}: {len(todo)} tiles measured, {len(all_tiles)} in the event")
        sar_ds.clear()
    return pd.DataFrame(rows)


def null_summary(offsets: pd.DataFrame) -> pd.DataFrame:
    """Per event: tiles, share clear, share beating the null (95th percentile and maximum), share doing both, and
    the median offset and direction consistency of the tiles that do both."""
    rows = []
    for ev, g in offsets.groupby("event", sort=True):
        both = g["clear"] & g["beats_null_p95"]
        rows.append({"event": ev, "tiles": len(g), "median_n_null": float(g["n_null"].median()),
                     "share_clear": float(g["clear"].mean()), "share_beats_null_p95": float(g["beats_null_p95"].mean()),
                     "share_beats_null_max": float(g["beats_null_max"].mean()), "share_clear_and_p95": float(both.mean()),
                     "median_offset_m_clear_and_p95": float(g.loc[both, "magnitude_m"].median()) if both.any()
                     else float("nan"),
                     "direction_R_clear_and_p95": mean_resultant_length(g.loc[both, "angle_deg"].to_numpy())})
    return pd.DataFrame(rows)


def overlay_tiles(offsets: pd.DataFrame, per_event: int = 3) -> pd.DataFrame:
    """The tiles shown as overlays: per event, the clear-and-beats-null tile with the highest gain, the clear tile
    with the lowest gain, and the median-gain tile (fixed rule, no choice by eye)."""
    picks = []
    for ev, g in offsets.groupby("event", sort=True):
        g = g.sort_values(["gain_z", "tile_id"])
        cand = []
        both = g[g["clear"] & g["beats_null_p95"]]
        if len(both):
            cand.append((both.iloc[-1]["tile_id"], "strongest clear tile that beats the null"))
        clear = g[g["clear"]]
        if len(clear):
            cand.append((clear.iloc[0]["tile_id"], "weakest clear tile"))
        cand.append((g.iloc[len(g) // 2]["tile_id"], "median-gain tile"))
        seen = []
        for t, why in cand:
            if t not in [s for s, _ in seen]:
                seen.append((t, why))
        picks += [{"event": ev, "tile_id": t, "why": why} for t, why in seen[:per_event]]
    return pd.DataFrame(picks)
