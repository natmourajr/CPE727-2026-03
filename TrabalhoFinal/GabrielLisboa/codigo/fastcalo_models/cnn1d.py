from typing import List, Sequence

import torch
import torch.nn as nn


class RingsCNN1D(nn.Module):
    """
    1D convolutions along the ring profile. The shower shapes, which have no spatial structure,
    are concatenated to the flattened convolutional features before the dense layers.
    """

    def __init__(self, n_rings: int = 100, n_shapes: int = 6, channels: Sequence[int] = (32, 64),
                 kernel_size: int = 3, head: Sequence[int] = (128, 64), dropout: float = 0.5) -> None:
        super().__init__()
        self.n_rings = n_rings
        layers: List[nn.Module] = []
        in_channels, length = 1, n_rings
        for i, out_channels in enumerate(channels):
            layers += [nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
                       nn.BatchNorm1d(out_channels), nn.ReLU()]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool1d(kernel_size=2))
                length //= 2
            in_channels = out_channels
        self.features = nn.Sequential(*layers, nn.Flatten())

        dense: List[nn.Module] = []
        width = in_channels * length + n_shapes
        for i, units in enumerate(head):
            dense += [nn.Linear(width, units), nn.ReLU()]
            if i == 0 and dropout > 0:
                dense.append(nn.Dropout(dropout))
            width = units
        self.head = nn.Sequential(*dense, nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rings, shapes = x[:, :self.n_rings], x[:, self.n_rings:]
        features = self.features(rings.unsqueeze(1))
        return self.head(torch.cat([features, shapes], dim=1))
