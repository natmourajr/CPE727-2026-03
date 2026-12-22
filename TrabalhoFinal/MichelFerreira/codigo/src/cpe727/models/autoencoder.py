"""Autoencoder with a regression head for temporal windows."""
from torch import Tensor, nn


class AutoencoderRegressor(nn.Module):
    """Reconstruct sensor windows and estimate RUL from their latent codes."""

    def __init__(self, window: int, features: int, latent: int = 16, hidden: int = 128) -> None:
        """Initialize the encoder, decoder, and regression head.

        Args:
            window: Number of cycles in each input window.
            features: Number of input features per cycle.
            latent: Size of the latent representation.
            hidden: Width of the encoder and decoder hidden layers.
        """
        super().__init__()

        self.window = window
        self.features = features
        
        size = window * features

        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, size),
        )
        self.regressor = nn.Linear(latent, 1)

    def encode(self, x: Tensor) -> Tensor:
        """Encode sensor windows into latent vectors.

        Args:
            x: Input tensor of shape (batch, window, features).

        Returns:
            Latent tensor of shape (batch, latent).
        """
        return self.encoder(x)

    def reconstruct(self, x: Tensor) -> Tensor:
        """Reconstruct sensor windows during autoencoder pretraining.

        Args:
            x: Input tensor of shape (batch, window, features).

        Returns:
            Reconstructed windows with the same shape as x.
        """
        return self.decoder(self.encode(x)).reshape(-1, self.window, self.features)

    def freeze_encoder(self) -> None:
        """Disable gradients for the encoder before fitting the regression head."""
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        """Predict RUL from the encoded windows.

        Args:
            x: Input tensor of shape (batch, window, features).

        Returns:
            RUL predictions of shape (batch,).
        """
        return self.regressor(self.encode(x)).squeeze(-1)
