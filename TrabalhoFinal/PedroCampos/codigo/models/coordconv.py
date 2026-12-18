"""
CoordConv (PLANO.md, seção 6, iteração 1): o baseline 4b com canais de posição fixos.

Na entrada de cada bloco conv do gerador/decoder e do crítico/encoder entram 8 canais fixos
(não treináveis), concatenados aos canais do bloco:
  - 7: one-hot da camada do calorímetro (PS, EM1, EM2, EM3, HAD1, HAD2, HAD3);
  - 1: índice radial normalizado dentro da camada, (i - início) / (tamanho - 1), em [0, 1].

Os canais são construídos nos 100 anéis e reamostrados por average pooling para o comprimento L
de cada bloco. As fronteiras das camadas (8, 72, 80, 88, 92, 96) são múltiplas de 4, então o
one-hot é exato em L = 50 e 25; em L = 13 vira a fração de cada camada em cada posição.

Onde entram (comprimento L na entrada do bloco):
  GeneratorCoord: 25, 50, 100 (os três blocos de interm_layers; a camada final fica como no baseline)
  CriticCoord / EncoderCoord: 100, 50, 25, 13 (os quatro blocos de intern_layers)

Fora isso, as redes são as do baseline (GeneratorBase, Critic, Encoder) e os LightningModules
são os mesmos (WGAN_GP_Base, R3GAN_Base, BVAE_Base): o teste mede o efeito da informação de
posição, não de mais capacidade. Parâmetros a mais, com NUM_CHANNELS_G = 32 e NUM_CHANNELS_C = 16:
7.680 no gerador e 5.760 no crítico/encoder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import GeneratorBase
from .WGAN import Critic
from .BVAE import Encoder

N_ANEIS = 100
INICIO_CAMADAS = (0, 8, 72, 80, 88, 92, 96, 100)  # PS, EM1, EM2, EM3, HAD1, HAD2, HAD3
N_COORD = len(INICIO_CAMADAS) - 1 + 1             # 7 one-hot + 1 índice radial


def canais_coord(comprimento: int) -> torch.Tensor:
    """Canais de posição (N_COORD, comprimento): one-hot da camada + índice radial na camada."""
    coord = torch.zeros(N_COORD, N_ANEIS)
    for k, (ini, fim) in enumerate(zip(INICIO_CAMADAS[:-1], INICIO_CAMADAS[1:])):
        coord[k, ini:fim] = 1.0
        coord[-1, ini:fim] = torch.linspace(0.0, 1.0, fim - ini)
    if comprimento != N_ANEIS:
        coord = F.adaptive_avg_pool1d(coord.unsqueeze(0), comprimento).squeeze(0)
    return coord


class ComCoord(nn.Module):
    """Concatena os canais de posição (fixos) à entrada (B, C, L) e aplica o bloco a (B, C + 8, L)."""

    def __init__(self, bloco: nn.Module, comprimento: int):
        super().__init__()
        self.bloco = bloco
        # Fixo e recalculável: fora do state_dict, para o checkpoint guardar só os pesos.
        self.register_buffer("coord", canais_coord(comprimento), persistent=False)

    def forward(self, x):
        coord = self.coord.unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.bloco(torch.cat([x, coord], dim=1))


class GeneratorCoord(GeneratorBase):
    """GeneratorBase com canais de posição na entrada dos blocos de L = 25, 50 e 100."""

    def __init__(self, z_dim=100, num_channels=32):
        super().__init__(z_dim=z_dim, num_channels=num_channels)
        c = num_channels
        self.interm_layers = nn.Sequential(
            ComCoord(self.make_up_layer(c + N_COORD, 4 * c), 25),
            ComCoord(self.make_up_layer(4 * c + N_COORD, 4 * c), 50),
            ComCoord(self.make_conv_layer(4 * c + N_COORD, 2 * c), 100),
        )


def _blocos_coord(make_layer, num_channels):
    """Os quatro blocos de descida de Critic/Encoder (L = 100, 50, 25, 13), com canais de posição."""
    nc = num_channels
    larguras = [(1, nc), (nc, 2 * nc), (2 * nc, 4 * nc), (4 * nc, 8 * nc)]
    return nn.Sequential(*[
        ComCoord(make_layer(entra + N_COORD, sai), comprimento)
        for (entra, sai), comprimento in zip(larguras, (100, 50, 25, 13))
    ])


class CriticCoord(Critic):
    """Critic com canais de posição na entrada dos blocos de L = 100, 50, 25 e 13."""

    def __init__(self, num_channels=64):
        super().__init__(num_channels=num_channels)
        self.intern_layers = _blocos_coord(self.make_dense_layer, num_channels)


class EncoderCoord(Encoder):
    """Encoder com canais de posição na entrada dos blocos de L = 100, 50, 25 e 13."""

    def __init__(self, num_channels=64):
        super().__init__(num_channels=num_channels)
        self.intern_layers = _blocos_coord(self.make_down_layer, num_channels)
