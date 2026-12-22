"""
Variante Soft sobre a referência v2 (PLANO.md, seção 7): GeneratorCoord com a projeção de
energia na saída, sum(sigma_i * x_i) = 0 (Beucler et al., 2021).

sigma é o desvio REAL do treino. Norm_Rings troca
std = 0 por 1 (placeholder), então std == 1.0 exato marca anel constante (o desvio verdadeiro
de um anel em energia normalizada é muito menor que 1). Esses anéis entram na projeção com
sigma = 0: ficam fora da restrição e a projeção não os mexe.

Os LightningModules são os mesmos de *_Coord (WGAN_GP_Base, R3GAN_Base, BVAE_Base).
"""
import numpy as np
import torch

from .coordconv import GeneratorCoord

N_RINGS = 100


class EnergyProjection:
    """Mixin: buffer `sigma` e projeção da saída (B, 1, 100) no hiperplano sum(sigma*x) = offset.

    Nos dados padronizados, x_i = (e_i - mu_i) / sigma_i e sum(e_i) = 1, então sum(sigma_i * x_i) = 1 - sum(mu_i)
    (= 0 quando sum(mu_i) = 1). A projeção é ortogonal e linear, logo o gradiente passa normalmente.
    """

    def _init_sigma(self, std_rings=None, mean_rings=None):
        # Buffer: vai no state_dict do checkpoint e acompanha o .to(device).
        # Sem std_rings fica em 1 (placeholder, sobrescrito ao carregar o checkpoint).
        self.register_buffer("sigma", torch.ones(N_RINGS))
        # Lado direito da restrição sum(sigma*x) = offset; 0 nos dados padronizados.
        self.register_buffer("offset", torch.zeros(()))
        if std_rings is not None:
            self.set_sigma(std_rings, mean_rings)

    def set_sigma(self, std_rings, mean_rings=None):
        sigma = torch.as_tensor(np.asarray(std_rings), dtype=torch.float32)
        self.sigma.copy_(sigma.to(self.sigma.device))
        if mean_rings is not None:
            self.offset.fill_(1.0 - float(np.asarray(mean_rings).sum()))

    def project_energy(self, x):
        x = x.squeeze(1)                                       # (B, 100)
        proj = ((x * self.sigma).sum(dim=1, keepdim=True) - self.offset) / (self.sigma ** 2).sum()
        return (x - self.sigma * proj).unsqueeze(1)            # (B, 1, 100)


class GeneratorCoordSoft(GeneratorCoord, EnergyProjection):
    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None):
        super().__init__(z_dim=z_dim, num_channels=num_channels)
        self._init_sigma(std_rings, mean_rings)

    def set_sigma(self, std_rings, mean_rings=None):
        std = np.array(std_rings, dtype=np.float64)
        std[std == 1.0] = 0.0  # placeholder de Norm_Rings: anel constante fica fora da restrição
        super().set_sigma(std, mean_rings)

    def forward(self, z):
        return self.project_energy(super().forward(z))
