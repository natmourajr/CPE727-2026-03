"""
V10-VAE (etapa2.md, Fase 1d): β-VAE zero-inflated (modelo hurdle) sobre a V3 do β-VAE (Coord + máscara,
sem Soft: o Soft aditivo destrói zeros exatos).

Conjunto Z (por fold): anéis não constantes com fração de zeros exatos (em energia) ≥ FRAC_Z no treino do
fold. No crack: EM1 11–15 e 17–23, EM3 80–81, HAD3 98–99. Vai para o config.json (CONJUNTO_Z).

Decoder (GeneratorCoordMaskZI): a última conv sai com 2 canais em vez de 1. Canal 0 = média μᵢ (todos os
anéis); canal 1 = logit de pᵢ = P(anel zero), usado só nos anéis de Z (fora de Z é ignorado).
+193 parâmetros em relação à V3.

Verossimilhança por anel, com x no espaço padronizado e zeroᵢ = (0 − meanᵢ)/stdᵢ:
  anel em Z, x = zeroᵢ:   −log pᵢ
  anel em Z, x ≠ zeroᵢ:   −log(1 − pᵢ) − log N(xᵢ; μᵢ, σ)
  anel fora de Z:          −log N(xᵢ; μᵢ, σ)   (como hoje, inclusive nos anéis constantes)
O zero é detectado no espaço de energia, |e| < TOL_ZERO (o critério do avaliar.py): no espaço padronizado,
|x − zeroᵢ| ≤ tolᵢ = max(TOL_ZERO/stdᵢ, 4·eps_float32·max(1, |zeroᵢ|)) — o segundo termo só cobre o
arredondamento em float32.

Amostragem:
  amostra_completa(z, σ): bᵢ ~ Bernoulli(pᵢ); bᵢ = 1 → zeroᵢ; senão μᵢ + σ·ε  (amostra do modelo, oficial);
  forward(z):             bᵢ ~ Bernoulli(pᵢ); bᵢ = 1 → zeroᵢ; senão μᵢ     (análogo de μ(z), usado no
                          val_js do treino e na linha "media" do avaliar.py).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BVAE_Base, GeneratorBase
from .mascara import GeneratorCoordMask, aneis_constantes

N_ANEIS = 100
FRAC_Z = 0.05
TOL_ZERO = 1e-9     # |e| < TOL_ZERO em energia conta como zero (mesmo critério do avaliar.py)


def conjunto_Z(dados_treino, std_rings, frac_min=FRAC_Z):
    """Índices dos anéis não constantes com fração de zeros (|e| < TOL_ZERO) ≥ frac_min no treino."""
    e = np.asarray(dados_treino, dtype=np.float64)
    frac = (np.abs(e) < TOL_ZERO).mean(axis=0)
    return np.where(~aneis_constantes(std_rings) & (frac >= frac_min))[0]


class GeneratorCoordMaskZI(GeneratorCoordMask):
    def __init__(self, z_dim=100, num_channels=32, std_rings=None, mean_rings=None, dados_treino=None):
        super().__init__(z_dim=z_dim, num_channels=num_channels, std_rings=std_rings)
        self.final_layer = nn.Conv1d(2 * num_channels, 2, kernel_size=3, stride=1, padding=1)
        # Placeholders (sobrescritos pelo checkpoint): Z vazio.
        self.register_buffer("em_Z", torch.zeros(N_ANEIS))
        self.register_buffer("zero_pad", torch.zeros(N_ANEIS))
        self.register_buffer("tol_pad", torch.zeros(N_ANEIS))
        if std_rings is not None:
            if mean_rings is None or dados_treino is None:
                raise ValueError("GeneratorCoordMaskZI precisa de std_rings, mean_rings e dados_treino (energia).")
            Z = conjunto_Z(dados_treino, std_rings)
            em_Z = torch.zeros(N_ANEIS)
            em_Z[torch.as_tensor(Z, dtype=torch.long)] = 1.0
            self.em_Z.copy_(em_Z)
            zero = (0.0 - np.asarray(mean_rings, dtype=np.float64)) / np.asarray(std_rings, dtype=np.float64)
            self.zero_pad.copy_(torch.as_tensor(zero, dtype=torch.float32))
            tol = np.maximum(TOL_ZERO / np.asarray(std_rings, dtype=np.float64),
                             4 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(zero)))
            self.tol_pad.copy_(torch.as_tensor(tol, dtype=torch.float32))

    def lista_Z(self):
        return [int(i) for i in torch.where(self.em_Z > 0)[0]]

    def cabecas(self, z):
        """(μ, logit): μ (B, 1, 100) com a máscara de anéis constantes; logit (B, 1, 100)."""
        h = GeneratorBase.forward(self, z)          # (B, 2, 100)
        return self.aplicar_mascara(h[:, :1]), h[:, 1:]

    def eh_zero(self, x):
        """x padronizado (B, 1, 100) → booleano: o anel está em Z e vale zero em energia."""
        return ((x - self.zero_pad).abs() <= self.tol_pad) & (self.em_Z > 0)

    def _com_zeros(self, valor, logit, gerador=None):
        p = torch.sigmoid(logit)
        u = torch.rand(p.shape, generator=gerador).to(p.device) if gerador is not None else torch.rand_like(p)
        b = (u < p) & (self.em_Z > 0)
        return torch.where(b, self.zero_pad.expand_as(valor), valor)

    def forward(self, z):
        mu, logit = self.cabecas(z)
        return self._com_zeros(mu, logit)

    def amostra_completa(self, z, sigma, gerador=None):
        mu, logit = self.cabecas(z)
        eps = torch.randn(mu.shape, generator=gerador).to(mu.device) if gerador is not None else torch.randn_like(mu)
        x = self.aplicar_mascara(mu + sigma * eps)
        return self._com_zeros(x, logit, gerador)


class BVAE_ZI(BVAE_Base):
    """BVAE_Base com a verossimilhança hurdle do GeneratorCoordMaskZI."""

    def perdas(self, x):
        mu_z, logvar = self.encode(x)
        dec = self.decoder
        mu, logit = dec.cabecas(self.reparametrizar(mu_z, logvar))
        quad = (mu - x) ** 2
        if self.log_sigma is None:
            gauss = 0.5 * quad
        else:
            log_sigma = torch.clamp(self.log_sigma, min=-6.0)
            gauss = 0.5 * quad * torch.exp(-2 * log_sigma) + log_sigma
        em_Z = (dec.em_Z > 0).expand_as(x)
        zero = dec.eh_zero(x)
        # −log p = softplus(−logit); −log(1 − p) = softplus(logit)
        nll = torch.where(em_Z, torch.where(zero, F.softplus(-logit), F.softplus(logit) + gauss), gauss)
        recon = nll.sum(dim=(1, 2)).mean()
        # mse: reconstrução "esperada" (zero onde p > 0,5), só para acompanhar
        x_hat = torch.where(em_Z & (logit > 0), dec.zero_pad.expand_as(mu), mu)
        mse = 0.5 * ((x_hat - x) ** 2).sum(dim=(1, 2)).mean()
        kl = (-0.5 * (1 + logvar - mu_z ** 2 - logvar.exp()).sum(dim=1)).mean()
        n_Z = em_Z[0].sum().clamp(min=1)
        self._diag_zi = {"bce_Z": float((torch.where(zero, F.softplus(-logit), F.softplus(logit)) * em_Z).sum(dim=(1, 2)).mean()),
                         "p_zero_medio_Z": float((torch.sigmoid(logit) * em_Z).sum() / (n_Z * x.shape[0])),
                         "frac_zero_dado_Z": float(zero.float().sum() / (n_Z * x.shape[0]))}
        return recon, kl, mse

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        for k, v in self._diag_zi.items():
            self.log(f"train_{k}", v, on_step=False, on_epoch=True)
        return loss


# ---------------------------------------------------------------------------------------------------------
# V10 nas GANs (etapa2.md, Fase 2): V3 + zero-inflated, mesmo conjunto Z do β-VAE.
# ---------------------------------------------------------------------------------------------------------
class GeneratorCoordMaskZIGAN(GeneratorCoordMaskZI):
    """Gerador V3 com um logit lᵢ(z) por anel de Z além do valor vᵢ(z) (última conv com 2 canais, +193 parâmetros).

    bᵢ = Gumbel-sigmoide straight-through com temperatura 1: na ida, bᵢ = 1[lᵢ + gᵢ > 0] com gᵢ ~ Logística(0, 1),
    que é exatamente uma Bernoulli(sigmoide(lᵢ)), então o crítico vê zeros exatos; na volta, o gradiente é o da
    sigmoide((lᵢ + gᵢ)/τ). Saída: xᵢ = bᵢ·zeroᵢ + (1 − bᵢ)·vᵢ nos anéis de Z; vᵢ nos demais. O mesmo procedimento
    vale no treino, na geração e na cópia EMA (em eval o gradiente não é usado e a amostra é a mesma Bernoulli).
    """
    TEMPERATURA = 1.0

    def forward(self, z):
        v, logit = self.cabecas(z)
        u = torch.rand_like(logit).clamp(1e-6, 1 - 1e-6)
        suave = torch.sigmoid((logit + torch.log(u) - torch.log1p(-u)) / self.TEMPERATURA)
        b = ((suave > 0.5).float() - suave).detach() + suave          # 0/1 na ida, gradiente da sigmoide na volta
        b = b * self.em_Z
        return b * self.zero_pad + (1.0 - b) * v

    @torch.no_grad()
    def diagnostico_zeros(self, z):
        """Por anel de Z: fração de zeros gerada e desvio de pᵢ = sigmoide(lᵢ) entre eventos (≈ 0: pᵢ ignora o z)."""
        _, logit = self.cabecas(z)
        p = torch.sigmoid(logit[:, 0])
        x = self.forward(z)[:, 0]
        zero = (x - self.zero_pad).abs() <= self.tol_pad
        return {i: (float(zero[:, i].float().mean()), float(p[:, i].std())) for i in self.lista_Z()}


class RegistroZeros:
    """Mixin de LightningModule (GANs com GeneratorCoordMaskZIGAN): no fim de cada época, nos 4096 z fixos
    (semente própria, não mexe no RNG do treino), grava no metrics.csv, com o gerador EMA:
      zi_frac_<i>, zi_dp_p_<i>: fração de zeros gerada e desvio de pᵢ entre eventos, por anel de Z;
      zi_frac_medio, zi_dp_p_medio: médias nos anéis de Z.
    """
    N_AMOSTRA_ZI = 4096
    SEED_ZI = 2025

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        g = getattr(self, "generator_ema", self.generator)
        estado = torch.random.get_rng_state()
        estado_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            torch.manual_seed(self.SEED_ZI)
            z = torch.randn(self.N_AMOSTRA_ZI, g.first_layer[0].in_features).to(self.device)
            diag = g.diagnostico_zeros(z)
        finally:
            torch.random.set_rng_state(estado)
            if estado_cuda is not None:
                torch.cuda.set_rng_state_all(estado_cuda)
        for i, (frac, dp) in diag.items():
            self.log(f"zi_frac_{i}", frac, on_step=False, on_epoch=True)
            self.log(f"zi_dp_p_{i}", dp, on_step=False, on_epoch=True)
        if diag:
            self.log("zi_frac_medio", float(np.mean([v[0] for v in diag.values()])), on_step=False, on_epoch=True)
            self.log("zi_dp_p_medio", float(np.mean([v[1] for v in diag.values()])), on_step=False, on_epoch=True)


from .base import WGAN_GP_Base, R3GAN_Base  # noqa: E402


class WGAN_GP_ZI(RegistroZeros, WGAN_GP_Base):
    """WGAN_GP_Base com o registro de zeros do zero-inflated."""


class R3GAN_ZI(RegistroZeros, R3GAN_Base):
    """R3GAN_Base com o registro de zeros do zero-inflated."""
