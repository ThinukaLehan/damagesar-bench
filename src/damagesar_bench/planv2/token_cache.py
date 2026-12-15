"""A8 (Plan v2): encode each tile once and re-use its tokens for many pooling methods.

The Gate 1 null with R = 100 needs outline, C2 (``matched``) and 100 random-shift poolings of the same DINOv3
tokens. Pooled features for all of them do not fit in memory at once, so the methods are run in groups; this
wrapper stores each tile's token grid on the local disk the first time it is encoded and returns the stored grid
afterwards, so every group uses the same tokens and the GPU encodes each tile once.

The cache key is the SHA-256 of the input image bytes and shape, so a cached grid is only ever returned for the
identical input. Grids are stored as float32 ``.npy`` files (exactly what ``Encoder.encode`` returns).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from ..encoders.base import Encoder


class CachedEncoder:
    """Wraps an encoder; ``encode`` reads from / writes to ``cache_dir``. Counts hits and misses."""

    def __init__(self, encoder: Encoder, cache_dir: str | Path):
        self.inner = encoder
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.name, self.patch_px, self.dim = encoder.name, encoder.patch_px, encoder.dim
        self.weights_revision = getattr(encoder, "weights_revision", None)
        self.hits = self.misses = 0

    @staticmethod
    def key(image: np.ndarray) -> str:
        a = np.ascontiguousarray(image, dtype=np.float32)
        h = hashlib.sha256(a.tobytes())
        h.update(repr(a.shape).encode())
        return h.hexdigest()

    def encode(self, image: np.ndarray) -> np.ndarray:
        p = self.cache / f"{self.name}_{self.key(image)}.npy"
        if p.exists():
            self.hits += 1
            return np.load(p)
        out = self.inner.encode(image)
        tmp = p.with_name(p.name + ".tmp.npy")
        np.save(tmp, np.asarray(out, dtype=np.float32))
        os.replace(tmp, p)
        self.misses += 1
        return out
