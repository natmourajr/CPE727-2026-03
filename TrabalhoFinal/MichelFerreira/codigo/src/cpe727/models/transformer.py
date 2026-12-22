"""Transformer encoder regression for temporal windows."""
import torch
from torch import Tensor, nn


class TransformerRegressor(nn.Module):
    """Estimate RUL using a temporal Transformer encoder."""

    def __init__(
        self,
        features: int,
        window: int,
        dimension: int = 64,
        heads: int = 4,
        layers: int = 2,
    ) -> None:
        """Initialize the feature projection, encoder, and regression head.

        Args:
            features: Number of input features per cycle.
            window: Maximum number of cycles in an input window.
            dimension: Embedding dimension.
            heads: Number of attention heads; must divide dimension.
            layers: Number of Transformer encoder layers.
        """
        super().__init__()
        self.projection = nn.Linear(features, dimension)
        self.position = nn.Parameter(torch.zeros(1, window, dimension))
        layer = nn.TransformerEncoderLayer(dimension, heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output = nn.Linear(dimension, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Predict RUL from the final encoded position.

        Args:
            x: Input tensor of shape (batch, cycles, features), where cycles
                does not exceed the configured window length.

        Returns:
            RUL predictions of shape (batch,).
        """
        encoded = self.encoder(self.projection(x) + self.position[:, :x.size(1)])
        return self.output(encoded[:, -1]).squeeze(-1)
