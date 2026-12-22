"""
V5 (PLANO.md, seções 4 e 7): V1 + máscara de anéis constantes + Soft multiplicativo.

O gerador despadroniza a própria saída, fixa os anéis constantes no valor real (máscara, como na V3)
e divide os anéis livres pela soma deles:

    e = x * std + mean
    e_livre' = e_livre * alvo / max(sum(e_livre), SOMA_MIN * alvo),   alvo = 1 - sum(mean_constantes)
    x' = (e' - mean) / std

A correção é proporcional ao valor de cada anel (não a sigma_i^2, como na projeção aditiva da V2,
que piorava HAD1). A soma do evento desnormalizado é exatamente 1 e os anéis constantes (96-97 no
crack) ficam fora do denominador. O crítico/encoder vê eventos já normalizados.

Proteção do denominador: abaixo de SOMA_MIN * alvo o evento não é normalizado a 1 (e o gradiente
da soma é 0). Com a inicialização padrão, a saída do G tem um deslocamento comum a todos os eventos
que depende da semente, e em alguns folds quase todo o lote começa no limite (PLANO.md, seção 7).
Por isso a V5 treina com ESCALA_INIT_SAIDA < 1 (training/config.py), que encolhe a última camada.

Contadores (atributos Python, não buffers: não vão para o checkpoint nem são copiados para o EMA):
em modo de treino, cada forward soma quantos eventos tiveram o denominador no limite. O
LightningModule (models/base.py, RegistroLimite) grava a fração por época no metrics.csv.

std/mean e a máscara são buffers persistentes: vão no checkpoint e no gerador EMA.
"""
import numpy as np
import torch

from .coordconv import GeneratorCoord
from .mascara import MascaraConstantes

N_ANEIS = 100
SOMA_MIN = 0.1


class GeneratorCoordSoftMult(GeneratorCoord, MascaraConstantes):
    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None):
        super().__init__(z_dim=z_dim, num_channels=num_channels)
        # Sem std/mean: identidade de padronização (placeholder, sobrescrito ao carregar o checkpoint).
        self.register_buffer("std_aneis", torch.ones(N_ANEIS))
        self.register_buffer("mean_aneis", torch.zeros(N_ANEIS))
        if std_rings is not None:
            self.set_normalizacao(std_rings, mean_rings)
        self._init_mascara(std_rings)
        self.zerar_contador_limite()

    def set_normalizacao(self, std_rings, mean_rings=None):
        self.std_aneis.copy_(torch.as_tensor(np.asarray(std_rings), dtype=torch.float32))
        if mean_rings is not None:
            self.mean_aneis.copy_(torch.as_tensor(np.asarray(mean_rings), dtype=torch.float32))

    # --- Fração de eventos com o denominador no limite ------------------------
    def zerar_contador_limite(self):
        self.n_limite = 0
        self.n_eventos = 0

    def soma_livres(self, x):
        """Soma dos anéis livres em energia normalizada, antes da divisão: (B, 1, 1)."""
        return ((x * self.std_aneis + self.mean_aneis) * self.livre).sum(dim=-1, keepdim=True)

    def alvo(self):
        """Energia que cabe aos anéis livres: 1 - energia dos anéis constantes."""
        return 1.0 - (self.mean_aneis * (1.0 - self.livre)).sum()

    @torch.no_grad()
    def fracao_limite(self, z):
        """Fração dos eventos gerados de z com o denominador no limite (sem mexer nos contadores)."""
        soma = self.soma_livres(super().forward(z))
        return float((soma < SOMA_MIN * self.alvo()).float().mean())

    # --- Forward ---------------------------------------------------------------
    def normalizar_energia(self, x):
        livre = self.livre
        alvo = self.alvo()
        e = (x * self.std_aneis + self.mean_aneis) * livre               # só os anéis livres
        soma = e.sum(dim=-1, keepdim=True)
        limite = SOMA_MIN * alvo
        if self.training:
            self.n_limite += int((soma < limite).sum())
            self.n_eventos += soma.numel()
        e = e * (alvo / soma.clamp(min=limite)) + self.mean_aneis * (1.0 - livre)
        return self.aplicar_mascara((e - self.mean_aneis) / self.std_aneis)

    def forward(self, z):
        return self.normalizar_energia(super().forward(z))
