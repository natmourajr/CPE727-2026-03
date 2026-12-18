"""
Peças do baseline 4b (PLANO.md, seção 4), comuns a WGAN-GP, R3GAN e B-VAE.

GeneratorBase: gerador das GANs e decoder do B-VAE. Em relação ao Generator de models/WGAN.py:
  - sem BatchNorm (só LeakyReLU 0.2), como no R3GAN;
  - projeção inicial estreita e corpo convolucional largo: com num_channels = 32 são
    167.329 parâmetros, 48% na Linear (o Generator atual com 8 canais tem 169.857, 95% na Linear).

Larguras com c = num_channels (c = 32 é a arquitetura do plano):

    z (z_dim) → Linear z_dim→25c + LReLU → view (c, 25)
    → Upsample×2 + Conv1d c→4c k3 + LReLU    → (4c, 50)
    → Upsample×2 + Conv1d 4c→4c k3 + LReLU   → (4c, 100)
    → Conv1d 4c→2c k3 + LReLU                → (2c, 100)
    → Conv1d 2c→1 k3 (linear)                → (1, 100)

EMAGerador: média móvel exponencial (EMA) dos pesos do gerador nos GANs (Yazıcı et al., 2019).
ZValFixo: o mesmo z de validação em todas as épocas, para curvas menos ruidosas.

WGAN_GP_Base e R3GAN_Base são WGAN_GP e R3GAN com EMA e z de validação fixo; BVAE_Base é o
BVAE com z de validação fixo. O treino em si não muda.
"""
import copy

import torch
import torch.nn as nn

from .WGAN import WGAN_GP
from .R3GAN import R3GAN
from .BVAE import BVAE


class GeneratorBase(nn.Module):
    def __init__(self, z_dim=100, num_channels=32):
        super().__init__()
        c = num_channels
        self.num_channels = c

        self.first_layer = nn.Sequential(
            nn.Linear(z_dim, c * 25),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.interm_layers = nn.Sequential(
            self.make_up_layer(c, 4 * c),
            self.make_up_layer(4 * c, 4 * c),
            self.make_conv_layer(4 * c, 2 * c),
        )
        self.final_layer = nn.Conv1d(2 * c, 1, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def make_up_layer(in_features, out_features):
        # [B, in, L] → Upsample (nearest) → [B, in, 2L] → Conv1d k3 p1 → [B, out, 2L]
        return nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv1d(in_features, out_features, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    @staticmethod
    def make_conv_layer(in_features, out_features):
        # [B, in, L] → Conv1d k3 p1 → [B, out, L]
        return nn.Sequential(
            nn.Conv1d(in_features, out_features, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, z):
        x = self.first_layer(z)                              # (B, 25c)
        x = x.view(x.shape[0], self.num_channels, 25)        # (B, c, 25)
        x = self.interm_layers(x)                            # (B, 2c, 100)
        return self.final_layer(x)                           # (B, 1, 100)


class EMAGerador:
    """
    Mixin de LightningModule com `self.generator`: mantém `generator_ema`, cópia do gerador com

        theta_ema <- d * theta_ema + (1 - d) * theta,    d = min(ema_decay, (1 + t) / (10 + t))

    atualizada após cada passo do otimizador do gerador (t = número de passos). O warmup em d
    evita que, no começo, o EMA fique preso aos pesos aleatórios da inicialização.

    O gerador cru é o que treina e o que o crítico vê. O EMA entra:
      - na validação (val_js_mean) e no train_js_mean: forward() amostra do EMA nesses trechos;
      - ao carregar um checkpoint: os pesos EMA são copiados para `generator`, então
        modelo.generator(z) e toda a análise já geram com o EMA (os crus seguem no arquivo,
        nas chaves `generator.*`). Por isso o checkpoint não serve para retomar o treino.

    A subclasse chama self._init_ema(ema_decay) no __init__, depois de criar self.generator.
    O otimizador do gerador deve ser o primeiro de self.optimizers() (como em WGAN_GP e R3GAN).
    """

    def _init_ema(self, ema_decay: float):
        self.generator_ema = copy.deepcopy(self.generator).requires_grad_(False).eval()
        self._ema_decay = ema_decay
        self._ema_steps = 0
        self._amostrar_ema = False
        self._ema_hook = None

    @torch.no_grad()
    def _update_ema(self, *_):
        self._ema_steps += 1
        d = min(self._ema_decay, (1 + self._ema_steps) / (10 + self._ema_steps))
        for p_ema, p in zip(self.generator_ema.parameters(), self.generator.parameters()):
            p_ema.lerp_(p.detach(), 1 - d)
        for b_ema, b in zip(self.generator_ema.buffers(), self.generator.buffers()):
            b_ema.copy_(b)

    def train(self, mode: bool = True):
        super().train(mode)
        self.generator_ema.eval()
        return self

    def forward(self, z):
        return (self.generator_ema if self._amostrar_ema else self.generator)(z)

    # --- Atualização: hook no passo do otimizador do gerador ------------------

    def on_fit_start(self):
        super().on_fit_start()
        opt_g = self.optimizers()[0].optimizer  # torch.optim por trás do LightningOptimizer
        self._ema_hook = opt_g.register_step_post_hook(self._update_ema)

    def on_fit_end(self):
        if self._ema_hook is not None:
            self._ema_hook.remove()
            self._ema_hook = None
        super().on_fit_end()

    # --- Métricas com o EMA ---------------------------------------------------

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._amostrar_ema = True

    def on_validation_epoch_end(self):
        try:
            super().on_validation_epoch_end()
        finally:
            self._amostrar_ema = False

    def on_train_epoch_end(self):
        self._amostrar_ema = True
        try:
            super().on_train_epoch_end()
        finally:
            self._amostrar_ema = False

    # --- Checkpoint -----------------------------------------------------------

    def on_load_checkpoint(self, checkpoint):
        """Os pesos EMA substituem os do gerador ao carregar (os crus seguem no arquivo)."""
        sd = checkpoint["state_dict"]
        n = len("generator_ema.")
        for k, v in [(k, v) for k, v in sd.items() if k.startswith("generator_ema.")]:
            sd["generator." + k[n:]] = v
        super().on_load_checkpoint(checkpoint)


class ZValFixo:
    """
    Mixin de LightningModule: a validação de toda época usa a mesma sequência aleatória.

    No início da validação o estado do RNG do torch (CPU e CUDA) é guardado e semeado com
    SEED_VAL; no fim, restaurado. Assim os z (e o ruído de reparametrização do VAE) da
    validação são os mesmos em todas as épocas, e o treino segue com a sequência que teria
    sem validação. Exige val_dataloader sem shuffle (como em train_kfold).
    """
    SEED_VAL = 12345

    def on_validation_epoch_start(self):
        self._rng_cpu = torch.random.get_rng_state()
        self._rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.SEED_VAL)
        super().on_validation_epoch_start()

    def on_validation_epoch_end(self):
        try:
            super().on_validation_epoch_end()
        finally:
            torch.random.set_rng_state(self._rng_cpu)
            if self._rng_cuda is not None:
                torch.cuda.set_rng_state_all(self._rng_cuda)


class RegistroLimite:
    """
    Mixin de LightningModule: grava no metrics.csv, por época, a fração de eventos com o denominador
    no limite nos geradores com normalização multiplicativa (V5, models/soft_mult.py). Com qualquer
    outro gerador não faz nada.

      frac_limite_treino: todos os forwards do gerador cru (GAN) ou do decoder sobre o z do encoder
                          (VAE) durante os passos de treino da época;
      frac_limite_amostra: 4096 z ~ N(0, 1) fixos (seed própria, não mexe no RNG do treino) no gerador
                           EMA (GAN) ou no decoder (VAE), no fim da época.
    """
    N_AMOSTRA_LIMITE = 4096
    SEED_LIMITE = 2024

    def _gerador_treino(self):
        return self.generator if hasattr(self, "generator") else self.decoder

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        g = self._gerador_treino()
        if hasattr(g, "zerar_contador_limite"):
            g.zerar_contador_limite()

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        g = self._gerador_treino()
        if not hasattr(g, "fracao_limite"):
            return
        self.log("frac_limite_treino", g.n_limite / max(g.n_eventos, 1), on_step=False, on_epoch=True)
        g_amostra = getattr(self, "generator_ema", g)
        rng = torch.Generator().manual_seed(self.SEED_LIMITE)
        z = torch.randn(self.N_AMOSTRA_LIMITE, g.first_layer[0].in_features, generator=rng).to(self.device)
        self.log("frac_limite_amostra", g_amostra.fracao_limite(z), on_step=False, on_epoch=True)


class WGAN_GP_Base(RegistroLimite, EMAGerador, ZValFixo, WGAN_GP):
    """WGAN_GP com EMA dos pesos do gerador (EMAGerador) e z de validação fixo (ZValFixo)."""

    def __init__(self, generator, critic, ema_decay: float = 0.999, **kwargs):
        super().__init__(generator=generator, critic=critic, **kwargs)
        self.save_hyperparameters("ema_decay")
        self._init_ema(ema_decay)


class R3GAN_Base(RegistroLimite, EMAGerador, ZValFixo, R3GAN):
    """R3GAN com EMA dos pesos do gerador (EMAGerador) e z de validação fixo (ZValFixo)."""

    def __init__(self, generator, critic, ema_decay: float = 0.999, **kwargs):
        super().__init__(generator=generator, critic=critic, **kwargs)
        self.save_hyperparameters("ema_decay")
        self._init_ema(ema_decay)


class BVAE_Base(RegistroLimite, ZValFixo, BVAE):
    """BVAE com z de validação fixo (ZValFixo). Decoder = GeneratorBase via MODELOS."""

    def __init__(self, decoder, encoder, **kwargs):
        super().__init__(decoder=decoder, encoder=encoder, **kwargs)
