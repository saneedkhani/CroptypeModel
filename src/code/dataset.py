"""Read-only access to the processed cropland pixels and the fixed splits (built by src/data/processing1.py and
src/data/processing2.py). Nothing here is fitted: normalisation statistics are computed in engine.fit() from the
training split only.

    data = PixelData(paths)
    X, y, idx = data.get("A", "tr")              # Test A training pixels: X (n, 77) float32, y (n,) int64, idx (n,)
    X, y, idx = data.get("A", "va", per_class=30) # smoke subset: <= 30 pixels per class (deterministic)
    data.classes("A")                             # {'index_to_cdl_code': [...], 'index_to_name': [...], ...}
Split names: "A", "B1" .. "B8" (leave one area out), "final" (production fit). Parts: "tr", "va", "te".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.code.common import FEATURES, Paths, read_json

SPLIT_PARTS = ("tr", "va", "te")


def scheme_of(split: str) -> str:
    return "B" if split.startswith("B") else "A"


def subsample_per_class(idx: np.ndarray, y_all: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """At most per_class pixels per class from idx (deterministic; same rule as processing2.cap_per_class)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y_all[idx]):
        ic = idx[y_all[idx] == c]
        out.append(rng.choice(ic, min(per_class, len(ic)), replace=False))
    return np.sort(np.concatenate(out)).astype(np.int64)


class PixelData:
    def __init__(self, paths: Paths):
        self.paths = paths
        man_p, sm_p = paths.processed / "manifest.json", paths.splits / "splits_manifest.json"
        for p, cmd in ((man_p, "python -m src.data.processing1 build"), (sm_p, "python -m src.data.processing2 build")):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing - run: {cmd}")
        self.manifest = read_json(man_p)
        self.splits_manifest = read_json(sm_p)
        if self.manifest["features"] != FEATURES:
            raise RuntimeError("feature order in the processed data differs from src/code/common.FEATURES")
        self.X = np.load(paths.processed / self.manifest["X"]["file"], mmap_mode="r")
        if list(self.X.shape) != self.manifest["X"]["shape"]:
            raise RuntimeError(f"X_cropland.npy shape {self.X.shape} != manifest {self.manifest['X']['shape']}")
        lab = np.load(paths.splits / "labels.npz")
        self.y = {"A": lab["yA"].astype(np.int64), "B": lab["yB"].astype(np.int64)}
        self.part = lab["part"].astype(np.int64)
        self._classes = {s: read_json(paths.splits / f"classes_{s}.json") for s in ("A", "B")}
        self._split_cache: dict[str, dict[str, np.ndarray]] = {}
        self._meta = None

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    def classes(self, split: str) -> dict:
        return self._classes[scheme_of(split)]

    def labels(self, split: str) -> np.ndarray:
        return self.y[scheme_of(split)]

    def indices(self, split: str, part: str, per_class: int | None = None, seed: int = 0) -> np.ndarray:
        if part not in SPLIT_PARTS:
            raise ValueError(f"part must be one of {SPLIT_PARTS}")
        if split not in self._split_cache:
            f = self.paths.splits / f"split_{split}.npz"
            if not f.exists():
                raise FileNotFoundError(f"{f} missing - known splits: {sorted(p.stem[6:] for p in self.paths.splits.glob('split_*.npz'))}")
            z = np.load(f)
            self._split_cache[split] = {k: z[k].astype(np.int64) for k in SPLIT_PARTS}
        idx = self._split_cache[split][part]
        if per_class:
            idx = subsample_per_class(idx, self.labels(split), per_class, seed)
        return idx

    def get(self, split: str, part: str, per_class: int | None = None, seed: int = 0, limit: int | None = None):
        idx = self.indices(split, part, per_class, seed)
        if limit is not None and len(idx) > limit:
            idx = np.sort(np.random.default_rng(seed).choice(idx, limit, replace=False))
        X = np.asarray(self.X[idx], dtype=np.float32)
        return X, self.labels(split)[idx], idx

    def meta(self):
        """Pixel metadata (aoi, row, col, lon, lat, block, cdl_code) - loaded on first use."""
        if self._meta is None:
            import pandas as pd

            self._meta = pd.read_csv(self.paths.processed / self.manifest["meta"]["file"])
        return self._meta


def check_processed(paths: Paths) -> Path:
    """Raise a clear error when the processed data is missing (used by CLIs before heavy work)."""
    PixelData(paths)
    return paths.processed
