"""
Variante "máscara de anéis constantes" sobre a referência v2 (PLANO.md, seção 7).

Anéis com desvio zero no treino do fold (no crack: HAD3 96 e 97, sempre 0) não são modelados: a saída
do gerador/decoder nesses anéis é fixada no valor constante. Sem a máscara, a rede emite qualquer
valor ali, que vira energia falsa ao desnormalizar (Norm_Rings guarda std = 1 nesses anéis, então o
erro aparece na escala da energia total).

No espaço padronizado o valor constante é sempre 0: x = (e - mean) / std com e = mean. Por isso a
máscara é uma multiplicação por `livre` (1 nos anéis modelados, 0 nos constantes); o gradiente
desses anéis é zero e o crítico/encoder recebe exatamente o valor real.

Os anéis constantes são detectados pelo placeholder de Norm_Rings: std == 1.0 exato (o desvio real
de um anel em energia normalizada é muito menor que 1). Isso exige dados padronizados (PADRONIZAR =
True); sem padronização todo std vale 1 e a máscara recusa o treino em vez de mascarar tudo.

`livre` é um buffer persistente: vai no checkpoint (e é copiado para o gerador EMA), então a análise
recupera a máscara do fold carregando o last.ckpt, sem precisar de std_rings.

Os LightningModules são os mesmos de *_Coord (WGAN_GP_Base, R3GAN_Base, BVAE_Base).
"""
import numpy as np
import torch

from .coordconv import GeneratorCoord
from .soft import GeneratorCoordSoft

N_ANEIS = 100


def aneis_constantes(std_rings) -> np.ndarray:
    """Máscara booleana (100,) dos anéis com desvio zero no treino (placeholder std == 1 de Norm_Rings)."""
    std = np.asarray(std_rings, dtype=np.float64)
    constantes = std == 1.0
    if constantes.all():
        raise ValueError("Todos os std_rings valem 1: dados sem padronização (PADRONIZAR = False). "
                         "A máscara de anéis constantes exige PADRONIZAR = True.")
    return constantes


class MascaraConstantes:
    """Mixin de nn.Module: buffer `livre` (1 = anel modelado, 0 = anel constante) e a máscara da saída."""

    def _init_mascara(self, std_rings=None):
        # Sem std_rings fica tudo livre (placeholder, sobrescrito ao carregar o checkpoint).
        self.register_buffer("livre", torch.ones(N_ANEIS))
        if std_rings is not None:
            self.set_mascara(std_rings)

    def set_mascara(self, std_rings):
        livre = torch.as_tensor(~aneis_constantes(std_rings), dtype=torch.float32)
        self.livre.copy_(livre.to(self.livre.device))

    def aplicar_mascara(self, x):
        return x * self.livre  # (B, 1, 100) * (100,): anéis constantes = 0 no espaço padronizado


class GeneratorCoordMask(GeneratorCoord, MascaraConstantes):
    """GeneratorCoord com os anéis constantes do fold fixados no valor constante."""

    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None):
        # mean_rings não é usado (o valor constante é 0 no espaço padronizado); aceito para
        # build_model passar os mesmos argumentos que aos geradores Soft.
        super().__init__(z_dim=z_dim, num_channels=num_channels)
        self._init_mascara(std_rings)

    def forward(self, z):
        return self.aplicar_mascara(super().forward(z))


class GeneratorCoordSoftMask(GeneratorCoordSoft, MascaraConstantes):
    """V4: GeneratorCoordSoft (projeção aditiva) com a máscara de anéis constantes.

    A projeção usa sigma = 0 nos anéis constantes, então não os altera e a restrição fica só nos
    anéis livres; a máscara fixa os constantes no valor real. Juntas, a soma de energia do evento
    desnormalizado é exatamente 1 (sem o resíduo dos anéis 96-97 da V2). As duas operações comutam.
    """

    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None):
        super().__init__(z_dim=z_dim, num_channels=num_channels, std_rings=std_rings, mean_rings=mean_rings)
        self._init_mascara(std_rings)

    def forward(self, z):
        return self.aplicar_mascara(super().forward(z))
