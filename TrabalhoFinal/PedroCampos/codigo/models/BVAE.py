"""
β-VAE (Higgins et al., ICLR 2017) para os anéis do calorímetro.

    encoder:  x (B, 1, 100) --convs--> h --fc_mu / fc_logvar--> (mu, logvar), cada um (B, z_dim)
    reparametrização:  z = mu + exp(logvar / 2) * eps,  eps ~ N(0, I)
    decoder:  z --Generator (models/WGAN.py)--> x_hat (B, 1, 100)

Perda por evento (média no batch):

    L = 0.5 * sum_i (x_i - x_hat_i)^2  +  beta * KL( N(mu, sigma^2) || N(0, I) )

O primeiro termo é a NLL de uma gaussiana com variância 1 (sem a constante). Com os anéis
padronizados (z-score), sigma = 1 trata toda a variância dos dados como ruído e o modelo
fica perto da média; com `sigma_decoder` = "compartilhado" ou "por_anel", log(sigma) é
aprendido (sigma-VAE, Rybkin et al. 2021) e o termo vira
    sum_i [ (x_i - x_hat_i)^2 / (2 sigma_i^2) + log sigma_i ].
Com beta = 1 a perda é o ELBO negativo; beta > 1 aperta o gargalo do espaço latente.

beta sobe linearmente de 0 até `beta` nas primeiras `warmup_epochs` épocas (KL annealing),
recalculado a cada passo: no início o modelo aprende a reconstruir antes de ser puxado
para a priori, o que reduz o colapso posterior.

Estabilidade numérica (outliers com |z| ~ 100 no crack fizeram logvar ~ 50 e o KL ~ 1e23;
o quadrado desse gradiente estourou o exp_avg_sq do Adam para inf e congelou os pesos):
  - logvar é limitado a [logvar_min, logvar_max] antes de qualquer exp;
  - a norma global do gradiente é cortada em `grad_clip` (None desliga). A norma antes do
    corte é registrada como `grad_norm`, para calibrar o limiar.

Para gerar, amostra-se z ~ N(0, I) e passa-se pelo decoder, exatamente como no gerador das
GANs. Por isso o decoder também é exposto como `.generator`: utils.gerar_tensores_falsos e
o TSTR funcionam sem mudança.
"""

import numpy as np
import pytorch_lightning as L
import torch
import torch.nn as nn

from analise.plot_config import N_BINS_DEFAULT
from analise.stats import calcular_js


class Encoder(nn.Module):
    """Espelho do Critic: (B, 1, 100) -> (B, out_features).

    Só extrai features; as cabeças mu/logvar ficam no BVAE, que conhece o z_dim. Assim o
    Encoder tem a mesma assinatura do Critic (só num_channels) e entra na tripla de MODELOS
    sem mudar quem o instancia.
    """

    def __init__(self, num_channels=64):
        super().__init__()
        # (B, 1, 100) -> (B, nc, 50) -> (B, 2nc, 25) -> (B, 4nc, 13) -> (B, 8nc, 7)
        self.intern_layers = nn.Sequential(
            self.make_down_layer(1, num_channels),
            self.make_down_layer(num_channels, num_channels * 2),
            self.make_down_layer(num_channels * 2, num_channels * 4),
            self.make_down_layer(num_channels * 4, num_channels * 8),
        )
        self.flatten = nn.Flatten()
        self.out_features = (num_channels * 8) * 7

    def make_down_layer(self, in_features, out_features):
        return nn.Sequential(
            nn.Conv1d(in_features, out_features, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.flatten(self.intern_layers(x))


class BVAE(L.LightningModule):
    """β-VAE com decoder = Generator e encoder = Encoder; um único otimizador para os dois."""

    def __init__(self, decoder, encoder,
                 optimizer=None, optimizer_kwargs=None,
                 scheduler=None, scheduler_kwargs=None,
                 z_dim=100, beta=1.0, warmup_epochs=0,
                 logvar_min=-10.0, logvar_max=10.0, grad_clip=10.0, sigma_decoder="fixo"):
        super().__init__()
        self.save_hyperparameters(ignore=['decoder', 'encoder', 'optimizer', 'scheduler'])

        self.decoder = decoder
        self.encoder = encoder
        self.fc_mu = nn.Linear(encoder.out_features, z_dim)
        self.fc_logvar = nn.Linear(encoder.out_features, z_dim)

        # Desvio padrão da gaussiana do decoder, p(x|z) = N(x_hat, sigma^2):
        #   "fixo": sigma = 1 (perda = 0.5 * soma dos quadrados);
        #   "compartilhado": um log(sigma) aprendido para os 100 anéis (sigma-VAE);
        #   "por_anel": um log(sigma) aprendido por anel.
        formas = {"compartilhado": (1, 1, 1), "por_anel": (1, 1, 100)}
        if sigma_decoder == "fixo":
            self.log_sigma = None
        elif sigma_decoder in formas:
            self.log_sigma = nn.Parameter(torch.zeros(formas[sigma_decoder]))
        else:
            raise ValueError(f"sigma_decoder inválido: {sigma_decoder!r} (fixo, compartilhado ou por_anel)")

        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.scheduler = scheduler
        self.scheduler_kwargs = scheduler_kwargs or {}

        self._val_real = []
        self._val_fake = []
        self._n_val = None

    @property
    def generator(self):
        """Alias do decoder: o resto do repositório gera amostras com modelo.generator(z)."""
        return self.decoder

    # ------------------------------------------------------------------
    # Modelo
    # ------------------------------------------------------------------
    def encode(self, x):
        h = self.encoder(x)
        # Limite no logvar: sem ele, exp(logvar) em reparametrizar e no KL pode estourar
        logvar = torch.clamp(self.fc_logvar(h), self.hparams.logvar_min, self.hparams.logvar_max)
        return self.fc_mu(h), logvar

    def reparametrizar(self, mu, logvar):
        # z = mu + sigma * eps: o sorteio fica em eps, então o gradiente passa por mu e sigma
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, z):
        return self.decoder(z)

    def perdas(self, x):
        """Retorna (recon, kl, mse), cada um já com a média sobre o batch.

        recon é a NLL gaussiana do decoder (sem a constante); mse = 0.5 * soma dos quadrados,
        que coincide com recon quando sigma = 1 e serve para comparar treinos com sigma diferente.
        """
        mu, logvar = self.encode(x)
        x_hat = self.decoder(self.reparametrizar(mu, logvar))
        quad = (x_hat - x) ** 2
        mse = 0.5 * quad.sum(dim=(1, 2)).mean()
        if self.log_sigma is None:
            recon = mse
        else:
            # piso em log(sigma) = -6 para sigma não ir a zero e a NLL a -inf
            log_sigma = torch.clamp(self.log_sigma, min=-6.0)
            nll = 0.5 * quad * torch.exp(-2 * log_sigma) + log_sigma
            recon = nll.sum(dim=(1, 2)).mean()
        # KL entre N(mu, sigma^2) e N(0, I), forma fechada, somada sobre as dimensões latentes
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean()
        return recon, kl, mse

    def beta_atual(self):
        warmup = self.hparams.warmup_epochs
        if warmup <= 0:
            return self.hparams.beta
        progresso = self.global_step / (warmup * self.trainer.num_training_batches)
        return self.hparams.beta * min(progresso, 1.0)

    # ------------------------------------------------------------------
    # Treino
    # ------------------------------------------------------------------
    def configure_optimizers(self):
        opt = self.optimizer(self.parameters(), **self.optimizer_kwargs)
        if self.scheduler is None:
            return opt
        # intervalo padrão do Lightning: scheduler.step() a cada época, como nas GANs
        return [opt], [self.scheduler(opt, **self.scheduler_kwargs)]

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        # Clipping aqui, e não no Trainer: o Trainer é compartilhado com as GANs, que usam
        # otimização manual e não aceitam gradient_clip_val.
        if self.hparams.grad_clip is None:
            return
        norma = torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.grad_clip)
        self.log('grad_norm', norma, on_step=False, on_epoch=True)

    def training_step(self, batch, batch_idx):
        recon, kl, mse = self.perdas(batch[0])
        beta = self.beta_atual()
        loss = recon + beta * kl

        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_recon', recon, on_step=False, on_epoch=True)
        self.log('train_kl', kl, on_step=False, on_epoch=True)
        self.log('train_mse', mse, on_step=False, on_epoch=True)
        if self.log_sigma is not None:
            self.log('sigma_medio', torch.exp(self.log_sigma).mean(), on_step=False, on_epoch=True)
        self.log('beta', beta, on_step=False, on_epoch=True)
        self.log('lr', self.optimizers().param_groups[0]['lr'], on_step=False, on_epoch=True)
        return loss

    # ------------------------------------------------------------------
    # Validação: perdas do VAE + val_js_mean comparável ao das GANs
    # ------------------------------------------------------------------
    def on_validation_epoch_start(self):
        self._val_real.clear()
        self._val_fake.clear()

    def validation_step(self, batch, batch_idx):
        data = batch[0]
        recon, kl, mse = self.perdas(data)
        self.log('val_recon', recon, on_step=False, on_epoch=True)
        self.log('val_mse', mse, on_step=False, on_epoch=True)
        self.log('val_kl', kl, on_step=False, on_epoch=True)
        # ELBO negativo com beta = 1, independente do warmup: comparável entre épocas
        self.log('val_elbo', recon + kl, on_step=False, on_epoch=True, prog_bar=True)

        # Amostras da priori, como na geração final (não reconstruções)
        z = torch.randn(data.size(0), self.hparams.z_dim, device=self.device)
        self._val_real.append(data.squeeze(1).cpu())
        self._val_fake.append(self(z).squeeze(1).cpu())

    def on_validation_epoch_end(self):
        real = torch.cat(self._val_real).numpy()
        fake = torch.cat(self._val_fake).numpy()
        self.log('val_js_mean', float(np.mean(calcular_js(real, fake, n_bins=N_BINS_DEFAULT))), prog_bar=True)
        self._n_val = real.shape[0]

    def on_train_epoch_end(self):
        train_data = self.trainer.train_dataloader.dataset.tensors[0]
        n = min(self._n_val or train_data.size(0), train_data.size(0))
        real = train_data[torch.randperm(train_data.size(0))[:n]].squeeze(1).cpu().numpy()

        self.decoder.eval()
        with torch.no_grad():
            fake = torch.cat([
                self(torch.randn(min(4096, n - i), self.hparams.z_dim, device=self.device)).squeeze(1).cpu()
                for i in range(0, n, 4096)]).numpy()
        self.decoder.train()

        self.log('train_js_mean', float(np.mean(calcular_js(real, fake, n_bins=N_BINS_DEFAULT))), prog_bar=False)
