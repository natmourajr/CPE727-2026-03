"""LSTM regression for temporal windows."""
from torch import Tensor, nn


class LSTMRegressor(nn.Module):
    """Estimate RUL from the final hidden state of an LSTM."""

    def __init__(self, features: int, hidden: int = 64) -> None:
        """Initialize the recurrent layer and regression head.

        Args:
            features: Number of input features per cycle.
            hidden: Number of LSTM hidden units.
        """
        super().__init__()
        self.lstm = nn.LSTM(features, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Predict RUL from the final recurrent state.

        Args:
            x: Input tensor of shape (batch, cycles, features).

        Returns:
            RUL predictions of shape (batch,).
        """
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1]).squeeze(-1)
