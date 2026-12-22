import pytest
import torch

from fastcalo_models import build_model

N_PARAMS = {"mlp_rings": 511, "mlp": 541, "kan": 17_332, "cnn1d": 425_345, "ftt": 21_025}


@pytest.mark.parametrize("name", list(N_PARAMS))
def test_shape_and_parameters(name):
    n_shapes = 0 if name == "mlp_rings" else 6
    model = build_model(name, n_rings=100, n_shapes=n_shapes).eval()
    out = model(torch.rand(4, 100 + n_shapes))
    assert out.shape == (4, 1)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == N_PARAMS[name]


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("svm")
