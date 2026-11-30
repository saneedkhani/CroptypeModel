"""Shared pytest fixtures.

Tests use the real processed data (src/data/processed/) when it exists. Tests that need it are skipped otherwise, except
the engine unit tests, which then fall back to a small synthetic fixture (unit tests only - never used for smoke tests,
HPO or results; see AGENTS.md "Real data only").
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.code.common import Paths  # noqa: E402


@pytest.fixture(scope="session")
def paths() -> Paths:
    return Paths(ROOT)


@pytest.fixture(scope="session")
def data(paths):
    from src.code.dataset import PixelData

    try:
        return PixelData(paths)
    except FileNotFoundError:
        return None


@pytest.fixture(scope="session")
def small_arrays(data):
    """(Xtr, ytr, Xva, yva, classes, source): tiny real subset if available, else a synthetic unit-test fixture."""
    if data is not None:
        Xtr, ytr, _ = data.get("A", "tr", per_class=40, seed=1)
        Xva, yva, _ = data.get("A", "va", per_class=10, seed=1)
        return Xtr, ytr, Xva, yva, data.classes("A"), "real"
    rng = np.random.default_rng(0)
    C = 5
    ytr, yva = rng.integers(0, C, 400), rng.integers(0, C, 100)
    Xtr = (rng.random((400, 77)) * 0.3 + ytr[:, None] * 0.05).astype(np.float32)
    Xva = (rng.random((100, 77)) * 0.3 + yva[:, None] * 0.05).astype(np.float32)
    classes = dict(index_to_cdl_code=list(range(1, C + 1)), index_to_name=[f"c{i}" for i in range(C)])
    return Xtr, ytr, Xva, yva, classes, "synthetic"


def require_data(data):
    if data is None:
        pytest.skip("processed data not built (python -m src.data.processing1 build && python -m src.data.processing2 build)")
