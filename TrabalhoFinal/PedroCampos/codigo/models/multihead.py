"""
7 cabeças (PLANO.md, seção 7): uma cabeça de saída por camada do calorímetro, no lugar da última
conv do gerador/decoder (CaloGAN: Paganini et al., 2018).

O tronco (GeneratorCoord até (2c, 100) = (64, 100)) é comum. Cada cabeça recebe as 64 features do
tronco recortadas na sua camada com 2 posições de margem de cada lado (a margem cobre o campo
receptivo das duas convs k3, então a borda da camada vê os anéis vizinhos de verdade):

    recorte (64, n + 4) → Conv1d 64→8 k3 p1 → LeakyReLU 0.2 → Conv1d 8→1 k3 p1 (linear)
    → só as n posições da camada (a margem é descartada)

Nas pontas do vetor (anel 0 e anel 99) a margem é preenchida com zeros, como o padding da conv
única do baseline. Parâmetros: 7 × 1.569 = 10.983 (a conv única tinha 193; +10.790).

Versões (nomes curtos das pastas: Kfold_<MODELO>_multihead e Kfold_<MODELO>_V7):
  multihead: V1 + 7 cabeças                         (GeneratorCoordMultihead)
  V7 (GANs):  V3 + 7 cabeças = Coord + máscara      (GeneratorCoordMultiheadMask)
  V7 (β-VAE): V4 + 7 cabeças = Coord + Soft + máscara (GeneratorCoordMultiheadSoftMask)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .coordconv import GeneratorCoord, INICIO_CAMADAS
from .mascara import GeneratorCoordMask, GeneratorCoordSoftMask

MARGEM = 2


class CabecasPorCamada(nn.Module):
    """(B, c, 100) → (B, 1, 100): uma cabeça por camada, com MARGEM posições de margem de cada lado."""

    def __init__(self, in_channels, canais_ocultos=8):
        super().__init__()
        self.camadas = list(zip(INICIO_CAMADAS[:-1], INICIO_CAMADAS[1:]))
        self.cabecas = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, canais_ocultos, kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv1d(canais_ocultos, 1, kernel_size=3, stride=1, padding=1),
            )
            for _ in self.camadas
        ])

    def ultimas_convs(self):
        """A última conv (linear) de cada cabeça: usada por ESCALA_INIT_SAIDA em build_model."""
        return [cabeca[-1] for cabeca in self.cabecas]

    def forward(self, x):
        x = F.pad(x, (MARGEM, MARGEM))                       # zeros fora dos anéis 0 e 99
        saidas = []
        for (ini, fim), cabeca in zip(self.camadas, self.cabecas):
            recorte = x[:, :, ini:fim + 2 * MARGEM]            # anéis ini-2 .. fim+1 (índices com pad)
            saidas.append(cabeca(recorte)[:, :, MARGEM:-MARGEM])
        return torch.cat(saidas, dim=-1)


class GeneratorCoordMultihead(GeneratorCoord):
    """multihead: GeneratorCoord (V1) com 7 cabeças no lugar da última conv."""

    def __init__(self, z_dim=100, num_channels=32):
        super().__init__(z_dim=z_dim, num_channels=num_channels)
        self.final_layer = CabecasPorCamada(2 * num_channels)


class GeneratorCoordMultiheadMask(GeneratorCoordMask):
    """V7 das GANs: GeneratorCoordMask (V3) com 7 cabeças no lugar da última conv."""

    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None):
        super().__init__(z_dim=z_dim, num_channels=num_channels, std_rings=std_rings, mean_rings=mean_rings)
        self.final_layer = CabecasPorCamada(2 * num_channels)


class GeneratorCoordMultiheadSoftMask(GeneratorCoordSoftMask):
    """V7 do β-VAE: GeneratorCoordSoftMask (V4) com 7 cabeças no lugar da última conv."""

    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None):
        super().__init__(z_dim=z_dim, num_channels=num_channels, std_rings=std_rings, mean_rings=mean_rings)
        self.final_layer = CabecasPorCamada(2 * num_channels)
