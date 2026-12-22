"""Convolutional regression for temporal windows."""
from torch import Tensor, nn


class CNNRegressor(nn.Module):
    """Estimate RUL using temporal convolutions and average pooling."""

    def __init__(self, features: int, filters: int = 64, kernel: int = 3) -> None:
        """Initialize the convolutional encoder and regression head.

        Args:
            features: Number of input features per cycle.
            filters: Number of output channels in each convolution.
            kernel: Temporal width of each convolutional kernel.
        """
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(features, filters, kernel, padding="same"),
            nn.ReLU(),
            nn.Conv1d(filters, filters, kernel, padding="same"),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.output = nn.Linear(filters, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Predict RUL for each input window.

        Args:
            x: Input tensor of shape (batch, cycles, features).

        Returns:
            RUL predictions of shape (batch,).
        """
        encoded = self.encoder(x.transpose(1, 2)).squeeze(-1)
        return self.output(encoded).squeeze(-1)
