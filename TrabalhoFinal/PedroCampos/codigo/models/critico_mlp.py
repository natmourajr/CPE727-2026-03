"""
V8a e V8b (etapa2.md, Fase 1a): crítico com cabeça não aditiva. Muda só a cabeça; o corpo convolucional
com CoordConv (CriticCoord) é o da referência.

O crítico da referência termina em 4 convs k3 stride 2 (7 posições, cada uma vendo ~31 anéis) e numa
única Linear 896 → 1, que soma as 7 janelas: um crítico aditivo não detecta dependência entre anéis que
nunca caem na mesma janela (ex.: PS × EM2, EM1 × HAD1, Teste B da verificação).

  V8a: Flatten → Linear 896 → 32 → LeakyReLU 0.2 → Linear 32 → 1 (sem normalização).
  V8b: V8a com as 7 somas de energia por camada do evento na entrada do MLP (896 + 7 → 32 → 1), como o
       discriminador do CaloGAN (Paganini et al., 2018) recebe as energias por camada.
       As somas saem da própria entrada padronizada, de forma diferenciável (o GP e o R1/R2 continuam
       valendo): e = x·std + mean nos anéis livres e o valor fixo nos constantes; soma por camada;
       somas padronizadas com média e desvio do treino do fold. Tudo em buffers persistentes (vão no
       checkpoint; a análise carrega sem precisar dos dados).
"""
import numpy as np
import torch
import torch.nn as nn

from .coordconv import CriticCoord, INICIO_CAMADAS
from .mascara import aneis_constantes

N_ANEIS = 100
N_CAMADAS = len(INICIO_CAMADAS) - 1
OCULTA = 32


def somas_por_camada(e):
    """(B, 100) → (B, 7): soma da energia em cada camada."""
    return torch.stack([e[:, i:j].sum(dim=1) for i, j in zip(INICIO_CAMADAS[:-1], INICIO_CAMADAS[1:])], dim=1)


class CriticCoordMLP(CriticCoord):
    """V8a: CriticCoord com a Linear final trocada por um MLP 896 → 32 → 1."""
    N_EXTRA = 0

    def __init__(self, num_channels=64):
        super().__init__(num_channels=num_channels)
        entrada = (num_channels * 8) * 7 + self.N_EXTRA
        self.final_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(entrada, OCULTA),
            nn.LeakyReLU(0.2),
            nn.Linear(OCULTA, 1),
        )


class CriticCoordMLPSomas(CriticCoordMLP):
    """V8b: V8a com as 7 somas de energia por camada (padronizadas) na entrada do MLP."""
    N_EXTRA = N_CAMADAS

    def __init__(self, num_channels=64, std_rings=None, mean_rings=None, dados_treino=None):
        super().__init__(num_channels=num_channels)
        # Placeholders (sobrescritos pelo checkpoint ao carregar): identidade.
        self.register_buffer("std_aneis", torch.ones(N_ANEIS))
        self.register_buffer("mean_aneis", torch.zeros(N_ANEIS))
        self.register_buffer("livre", torch.ones(N_ANEIS))
        self.register_buffer("somas_mean", torch.zeros(N_CAMADAS))
        self.register_buffer("somas_std", torch.ones(N_CAMADAS))
        if std_rings is not None:
            self.set_estatisticas(std_rings, mean_rings, dados_treino)

    def set_estatisticas(self, std_rings, mean_rings, dados_treino):
        if mean_rings is None or dados_treino is None:
            raise ValueError("CriticCoordMLPSomas precisa de std_rings, mean_rings e dados_treino (energia).")
        f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32)
        self.std_aneis.copy_(f(std_rings))
        self.mean_aneis.copy_(f(mean_rings))
        self.livre.copy_(f(~aneis_constantes(std_rings)))
        somas = somas_por_camada(torch.as_tensor(np.asarray(dados_treino, dtype=np.float64)))
        self.somas_mean.copy_(f(somas.mean(0).numpy()))
        self.somas_std.copy_(f(somas.std(0).clamp(min=1e-12).numpy()))

    def somas_padronizadas(self, x):
        """x padronizado (B, 1, 100) → (B, 7): somas de energia por camada, padronizadas."""
        x = x.squeeze(1)
        e = (x * self.std_aneis + self.mean_aneis) * self.livre + self.mean_aneis * (1.0 - self.livre)
        return (somas_por_camada(e) - self.somas_mean) / self.somas_std

    def forward(self, x):
        h = torch.flatten(self.intern_layers(x), 1)                  # (B, 896)
        h = torch.cat([h, self.somas_padronizadas(x)], dim=1)       # (B, 903)
        return self.final_layer(h)                                   # Flatten é identidade aqui
