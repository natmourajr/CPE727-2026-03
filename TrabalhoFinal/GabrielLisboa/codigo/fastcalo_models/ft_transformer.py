"""
FT-Transformer (Gorishniy et al., "Revisiting Deep Learning Models for Tabular Data", 2021).

Each scalar feature j becomes the token x_j * W_j + b_j and a [CLS] token is prepended. With
`groups`, the leading features are split into contiguous groups (the rings of each calorimeter
layer) and each group is projected into a single token.
"""

from typing import Optional, Sequence

import torch
import torch.nn as nn


class FeatureTokenizer(nn.Module):
    """(batch, n_features) -> (batch, 1 + n_features, d_token), [CLS] first."""

    def __init__(self, n_features: int, d_token: int) -> None:
        super().__init__()
        bound = d_token ** -0.5
        self.weight = nn.Parameter(torch.empty(n_features, d_token).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, d_token).uniform_(-bound, bound))
        self.cls = nn.Parameter(torch.empty(1, 1, d_token).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        return torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)


class GroupTokenizer(nn.Module):
    """(batch, sum(groups) + n_scalars) -> (batch, 1 + len(groups) + n_scalars, d_token), [CLS] first."""

    def __init__(self, groups: Sequence[int], n_scalars: int, d_token: int) -> None:
        super().__init__()
        self.groups = list(groups)
        self.projections = nn.ModuleList(nn.Linear(size, d_token) for size in self.groups)
        self.scalars = FeatureTokenizer(n_scalars, d_token)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_grouped = sum(self.groups)
        parts = torch.split(x[:, :n_grouped], self.groups, dim=1)
        grouped = torch.stack([proj(part) for proj, part in zip(self.projections, parts)], dim=1)
        scalars = self.scalars(x[:, n_grouped:])
        return torch.cat([scalars[:, :1], grouped, scalars[:, 1:]], dim=1)


class FTTransformer(nn.Module):
    """(batch, n_features) -> (batch, 1) logits, read from the [CLS] token."""

    def __init__(
        self,
        n_features: int,
        d_token: int = 32,
        n_blocks: int = 2,
        n_heads: int = 4,
        d_ffn: int = 64,
        attention_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
        groups: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        if groups:
            self.tokenizer = GroupTokenizer(groups, n_features - sum(groups), d_token)
        else:
            self.tokenizer = FeatureTokenizer(n_features, d_token)
        block = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_ffn, dropout=ffn_dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        block.self_attn.dropout = attention_dropout
        self.blocks = nn.TransformerEncoder(block, num_layers=n_blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.blocks(self.tokenizer(x))
        return self.head(tokens[:, 0])
