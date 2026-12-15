"""A7 (Plan v2): encoder features joined with the four image-free geometry features.

The joined table is an ordinary building-features table (ADR 0002): the encoder's columns ``f0000 ... f(d-1)``
followed by the geometry columns renamed ``f(d) ... f(d+3)``. Its encoder is ``<encoder>+geometry`` and its
pooling is the encoder's pooling, so it goes through the same probes (standardised together, as all features
are), folds and statistics.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ..config import EventsConfig
from ..contracts import KEYS, feature_columns, feature_name, validate_building_features

SUFFIX = "+geometry"


class CombineError(ValueError):
    pass


def combined_name(encoder: str) -> str:
    return f"{encoder}{SUFFIX}"


def with_geometry(enc_feats: pd.DataFrame, geo_feats: pd.DataFrame, events: EventsConfig,
                  today: date | None = None) -> pd.DataFrame:
    """Join one encoder setting with the image-free features on the building keys (one-to-one, same buildings)."""
    for name, df in (("encoder", enc_feats), ("geometry", geo_feats)):
        s = df[["encoder", "pooling"]].drop_duplicates()
        if len(s) != 1:
            raise CombineError(f"{name} features: give one (encoder, pooling) setting, got {len(s)}")
    if geo_feats["encoder"].iloc[0] != "imagefree":
        raise CombineError("geometry features must be the image-free control (encoder 'imagefree')")
    ka = set(map(tuple, enc_feats[list(KEYS)].to_numpy().tolist()))
    kb = set(map(tuple, geo_feats[list(KEYS)].to_numpy().tolist()))
    if ka != kb:
        raise CombineError(f"the two tables hold different buildings ({len(ka - kb)} only in the encoder "
                           f"table, {len(kb - ka)} only in the geometry table)")
    fe, fg = feature_columns(enc_feats), feature_columns(geo_feats)
    d = len(fe)
    geo = geo_feats[list(KEYS) + ["damaged"] + fg].rename(columns={c: feature_name(d + i) for i, c in enumerate(fg)})
    out = enc_feats.merge(geo, on=list(KEYS), how="inner", validate="one_to_one", suffixes=("", "_geo"))
    a, b = out["damaged"], out.pop("damaged_geo")
    if not ((a.isna() & b.isna()) | (a.astype("boolean") == b.astype("boolean")).fillna(False)).all():
        raise CombineError("the two tables disagree on the damage label")
    out["encoder"] = combined_name(enc_feats["encoder"].iloc[0])
    validate_building_features(out, events, today)
    return out
