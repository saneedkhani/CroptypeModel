"""Training engine: resume is exact, guards fire, cropland gate, config precedence and hashing, exports."""
import numpy as np
import pytest
import torch

from src.code.common import load_train_config, resolve_model_config, training_hash
from src.code.engine import (NonFiniteError, Predictor, apply_cropland_gate, export_inference, fit, load_record)


def _cfg(paths, model="tempcnn", **over):
    o = {"runtime.device": "cpu", "train.batch_size": 64}
    o.update(over)
    return resolve_model_config(load_train_config(paths, paths.configs / "train_config.yaml"), model, o)


@pytest.mark.parametrize("model", ["tempcnn", "ltae"])
def test_interrupted_resume_equals_straight_run(paths, small_arrays, tmp_path, model):
    Xtr, ytr, Xva, yva, cls, _ = small_arrays
    rc = _cfg(paths, model, **{"scheduler.name": "cosine"})
    fit(rc, Xtr, ytr, Xva, yva, cls, tmp_path / "straight", max_epochs=3, patience=99)
    first = fit(rc, Xtr, ytr, Xva, yva, cls, tmp_path / "resumed", max_epochs=3, patience=99, session_epochs=1)
    assert first["stop_reason"] == "session_limit" and first["epochs_run"] == 1
    second = fit(rc, Xtr, ytr, Xva, yva, cls, tmp_path / "resumed", max_epochs=3, patience=99)
    assert second["mode"] == "resumed" and second["epochs_run"] == 3
    a = torch.load(tmp_path / "straight" / "latest.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed" / "latest.pt", weights_only=True)
    assert all(torch.equal(a["model_state"][k], b["model_state"][k]) for k in a["model_state"])
    assert [r["val_macro_F1"] for r in a["state"]["history"]] == [r["val_macro_F1"] for r in b["state"]["history"]]
    assert sorted(p.name for p in (tmp_path / "resumed" / "checkpoints").iterdir()) == [f"epoch_trained_00{i}.pt" for i in (1, 2, 3)]


def test_resume_refuses_other_settings(paths, small_arrays, tmp_path):
    Xtr, ytr, Xva, yva, cls, _ = small_arrays
    fit(_cfg(paths), Xtr, ytr, Xva, yva, cls, tmp_path / "r", max_epochs=1, patience=99)
    with pytest.raises(RuntimeError, match="different settings"):
        fit(_cfg(paths, **{"optim.lr": 0.05}), Xtr, ytr, Xva, yva, cls, tmp_path / "r", max_epochs=2, patience=99)


def test_nonfinite_input_rejected(paths, small_arrays):
    Xtr, ytr, Xva, yva, cls, _ = small_arrays
    X = Xtr.copy()
    X[0, 0] = np.nan
    with pytest.raises(NonFiniteError):
        fit(_cfg(paths), X, ytr, Xva, yva, cls, None, max_epochs=1)


def test_hash_ignores_epochs_and_runtime(paths):
    a = _cfg(paths, **{"train.epochs": 10, "runtime.eval_batch_size": 1})
    b = _cfg(paths, **{"train.epochs": 99, "runtime.eval_batch_size": 9})
    c = _cfg(paths, **{"optim.lr": 0.123})
    assert training_hash(a) == training_hash(b) != training_hash(c)


def test_config_precedence(paths):
    rc = resolve_model_config(load_train_config(paths, paths.configs / "train_config.yaml"), "ltae", {"optim.lr": 0.5})
    assert rc["optim"]["lr"] == 0.5                      # override > model section
    assert rc["loss"]["name"] == "focal"                 # model section > global default
    assert rc["data"]["train_cap"] == 10000              # global default


def test_cropland_gate():
    p = np.array([0.0, 0.3499, 0.35, 0.9, np.nan, -1.0], np.float32)
    assert apply_cropland_gate(p, 0.35).tolist() == [False, False, True, True, False, False]
    assert apply_cropland_gate(None, 0.35, n=3).all()


def test_export_and_predictor(paths, small_arrays, tmp_path):
    Xtr, ytr, Xva, yva, cls, _ = small_arrays
    fit(_cfg(paths), Xtr, ytr, Xva, yva, cls, tmp_path / "e", max_epochs=1, patience=99)
    rec = load_record(tmp_path / "e" / "best.pt")
    info = export_inference(rec, tmp_path / "x.pt", tmp_path / "x_frozen.pt", parity_X=Xva[:50])
    assert info["frozen"] and info["parity_max_abs_diff"] < 1e-4
    p1, p2 = Predictor(tmp_path / "x.pt", "cpu"), Predictor(tmp_path / "x_frozen.pt", "cpu")
    assert np.abs(p1.predict_proba(Xva) - p2.predict_proba(Xva)).max() < 1e-4
    out = p1.predict(Xva, cropland_prob=np.where(np.arange(len(Xva)) % 2 == 0, 0.9, 0.1))
    assert (out["cdl_code"][1::2] == 0).all() and (out["cdl_code"][0::2] > 0).all()
    assert np.isnan(out["confidence"][1::2]).all()
