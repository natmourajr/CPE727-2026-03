import torch.nn as nn

from TSTR.models.base import BaseBinaryClassifier


class ModelMLP(BaseBinaryClassifier):
    """
    The Ringer MLP: one hidden layer of 5 neurons over all 100 rings.

    Everything except the architecture lives in BaseBinaryClassifier.
    """

    def build_network(self, input_dim: int = 100) -> nn.Module:
        """(Batch, input_dim) -> (Batch, 1) logits."""
        return nn.Sequential(
            nn.Linear(input_dim, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )
