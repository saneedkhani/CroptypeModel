"""Processed data and splits (real data; skipped when src/data/processed/ is not built)."""
import numpy as np

from src.code.common import FEATURES, read_json
from tests.conftest import require_data


def test_reference_check_passed(paths, data):
    require_data(data)
    sm = read_json(paths.splits / "splits_manifest.json")
    assert sm["reference_check"].get("all") is True, sm["reference_check"]


def test_arrays_consistent(paths, data):
    require_data(data)
    assert data.X.shape == (data.n, len(FEATURES))
    rows = np.random.default_rng(0).choice(data.n, 5000, replace=False)
    assert np.isfinite(np.asarray(data.X[np.sort(rows)])).all()
    assert len(data.labels("A")) == data.n == len(data.part)


def test_split_a_disjoint_and_counts(paths, data):
    require_data(data)
    tr, va, te = (data.indices("A", p) for p in ("tr", "va", "te"))
    assert not (set(tr) & set(te)) and not (set(tr) & set(va)) and not (set(va) & set(te))
    assert (data.part[tr] == 0).all() and (data.part[va] == 1).all() and (data.part[te] == 2).all()
    ref = read_json(paths.configs / "reference_testA.json")
    assert np.bincount(data.labels("A")[tr], minlength=34).tolist() == ref["testA_train"]
    assert len(te) == ref["testA_test_total"]


def test_loao_folds_hold_out_one_area(paths, data):
    require_data(data)
    area = data.meta()["aoi"].to_numpy()
    for a in range(1, 9):
        tr, te = data.indices(f"B{a}", "tr"), data.indices(f"B{a}", "te")
        assert (area[te] == a).all() and (area[tr] != a).all()


def test_smoke_subset_deterministic(data):
    require_data(data)
    a = data.indices("A", "tr", per_class=50, seed=3)
    b = data.indices("A", "tr", per_class=50, seed=3)
    assert np.array_equal(a, b) and np.bincount(data.labels("A")[a]).max() <= 50
