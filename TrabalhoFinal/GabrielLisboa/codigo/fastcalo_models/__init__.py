from typing import Callable, Dict

import torch.nn as nn

from fastcalo_models.cnn1d import RingsCNN1D
from fastcalo_models.ft_transformer import FTTransformer
from fastcalo_models.kan import KAN, KANLinear, kan_classifier

# Rings per calorimeter layer: PS, EM1, EM2, EM3, HAD1, HAD2, HAD3.
LAYER_RINGS = (8, 64, 8, 8, 4, 4, 4)


def mlp(n_rings: int = 100, n_shapes: int = 6, hidden: int = 5) -> nn.Module:
    """Ringer baseline: one hidden layer."""
    return nn.Sequential(nn.Linear(n_rings + n_shapes, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def cnn1d(n_rings: int = 100, n_shapes: int = 6, **kwargs) -> nn.Module:
    return RingsCNN1D(n_rings, n_shapes, **kwargs)


def kan(n_rings: int = 100, n_shapes: int = 6, **kwargs) -> nn.Module:
    return kan_classifier(n_rings + n_shapes, **kwargs)


def ftt(n_rings: int = 100, n_shapes: int = 6, **kwargs) -> nn.Module:
    """One token per calorimeter layer and one per shower shape, plus [CLS]."""
    return FTTransformer(n_rings + n_shapes, groups=LAYER_RINGS, **kwargs)


MODELS: Dict[str, Callable[..., nn.Module]] = {
    "mlp_rings": mlp,
    "mlp": mlp,
    "kan": kan,
    "cnn1d": cnn1d,
    "ftt": ftt,
}

# Models trained on the rings alone.
RINGS_ONLY = {"mlp_rings"}


def build_model(name: str, **kwargs) -> nn.Module:
    """(batch, n_rings + n_shapes) -> (batch, 1) logits."""
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {', '.join(MODELS)}.")
    return MODELS[name](**kwargs)


__all__ = ["MODELS", "RINGS_ONLY", "LAYER_RINGS", "build_model", "mlp", "cnn1d", "kan", "ftt",
           "RingsCNN1D", "FTTransformer", "KAN", "KANLinear"]
