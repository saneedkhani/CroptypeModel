"""Every architecture: shapes, finite outputs, gradients, strict parameter names, frozen-export parity."""
import pytest
import torch

from src.code.common import NB, T, load_yaml
from src.code.models import MODELS, InferenceWrapper, build_model, count_parameters


@pytest.fixture(scope="module")
def defaults(paths):
    return load_yaml(paths.configs / "train_config.yaml")["models"]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_forward_backward(name, defaults):
    torch.manual_seed(0)
    m = build_model(name, 34, defaults[name]["model"])
    x = torch.randn(16, T, NB)
    out = m(x)
    assert out.shape == (16, 34)
    assert torch.isfinite(out).all()
    out.logsumexp(1).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    assert count_parameters(m) > 1000


@pytest.mark.parametrize("name", sorted(MODELS))
def test_frozen_export_matches(name, defaults):
    torch.manual_seed(0)
    m = build_model(name, 11, defaults[name]["model"]).eval()
    w = InferenceWrapper(m, torch.zeros(NB), torch.ones(NB)).eval()
    x = torch.randn(64, T * NB)
    with torch.no_grad():
        ref = w(x)
        ts = torch.jit.freeze(torch.jit.trace(w, torch.randn(4, T * NB), check_trace=False))
        got = ts(x)
        one = ts(x[:1])                                          # single pixel (batch size 1)
    assert torch.allclose(ref.sum(1), torch.ones(64), atol=1e-5)
    assert float((ref - got).abs().max()) < 1e-5
    assert float((ref[:1] - one).abs().max()) < 1e-5


def test_unknown_parameter_rejected():
    with pytest.raises(ValueError):
        build_model("tempcnn", 34, {"hidden_dim": 64})          # typo of hidden_dims


def test_invalid_architecture_rejected():
    with pytest.raises(ValueError):
        build_model("transformer", 34, {"d_model": 30, "n_head": 4})
