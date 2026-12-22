"""
R3GAN (Huang et al., NeurIPS 2024): perda relativística pareada (RpGAN) com as
penalidades de gradiente R1 (nos reais) e R2 (nos falsos).

Usa o mesmo Generator e Critic da WGAN-GP (models/WGAN.py), de modo que a diferença
para a WGAN-GP está só na perda. O gamma das penalidades decai em cosseno de
gamma_inicial até gamma_final ao longo do treino, recalculado a cada passo.

Construído em notebooks/antigos/R3GAN/Etapa_1_Perda.ipynb e Etapa_2_LightningModule.ipynb.
"""

import math

import numpy as np
import pytorch_lightning as L
import torch
import torch.nn.functional as F

from analise.plot_config import N_BINS_DEFAULT
from analise.stats import calcular_js


class R3GAN(L.LightningModule):
    """RpGAN + R1 + R2 com gamma em decaimento cosseno; 1 passo do crítico por passo do gerador."""

    def __init__(self, generator, critic,
                 optimizer_g=None, optimizer_c=None,
                 optimizer_g_kwargs=None, optimizer_c_kwargs=None,
                 scheduler_g=None, scheduler_c=None,
                 scheduler_g_kwargs=None, scheduler_c_kwargs=None,
                 z_dim=100, gamma_inicial=0.05, gamma_final=0.005, epocas_gamma=None):
        # epocas_gamma: época em que o gamma chega em gamma_final e fica constante depois.
        # None (padrão, todos os treinos até 09/12) = max_epochs do Trainer: o cosseno ocupa o treino todo.
        super().__init__()
        self.automatic_optimization = False
        self.save_hyperparameters(ignore=[
                    'generator', 'critic',
                    'optimizer_g', 'optimizer_c', 'optimizer',
                    'scheduler_g', 'scheduler_c', 'scheduler'])
        
        self.generator = generator
        self.critic = critic
        
        self.optimizer_g = optimizer_g
        self.optimizer_c = optimizer_c
        self.optimizer_g_kwargs = optimizer_g_kwargs or {}
        self.optimizer_c_kwargs = optimizer_c_kwargs or {}

        self.scheduler_g = scheduler_g
        self.scheduler_c = scheduler_c
        self.scheduler_g_kwargs = scheduler_g_kwargs or {}
        self.scheduler_c_kwargs = scheduler_c_kwargs or {}

        self._val_real = []
        self._val_fake = []
        self._n_val = None

    def gamma_atual(self, progresso):
        ajuste = (self.hparams.gamma_inicial - self.hparams.gamma_final)*(1 + math.cos(math.pi * min(progresso,1.0)))/2
        gamma = self.hparams.gamma_final + ajuste
        return gamma

    def perda_rpgan_d(self, d_real, d_fake):
        return F.softplus(d_fake - d_real).mean()

    def perda_rpgan_g(self, d_real, d_fake):
        return F.softplus(d_real - d_fake).mean()

    def penalidade_r1(self, x_real, gamma):
        x = x_real.clone().detach().requires_grad_(True)
        d_real = self.critic(x)
        grad_x = torch.autograd.grad(d_real.sum(),x, create_graph=True)
        R1 = gamma / 2 * grad_x[0].pow(2).flatten(1).sum(dim=1).mean()
        return R1 

    def penalidade_r2(self, x_fake, gamma):
        x = x_fake.clone().detach().requires_grad_(True)
        d_fake = self.critic(x)
        grad_x = torch.autograd.grad(d_fake.sum(),x, create_graph=True)
        R2 = gamma / 2 * grad_x[0].pow(2).flatten(1).sum(dim=1).mean()
        return R2

    def training_step(self, batch, batch_idx):
        x_real = batch[0]        
        B = x_real.size(0)
        opt_g, opt_c = self.optimizers()
        self.toggle_optimizer(opt_c)

        # Treina o crítico
        with torch.no_grad():
                z = torch.randn(B, self.hparams.z_dim, device=self.device)
                x_fake = self.generator(z)
        
        d_fake = self.critic(x_fake)
        d_real = self.critic(x_real)
        n = self.trainer.num_training_batches
        epocas_gamma = self.hparams.get("epocas_gamma") or self.trainer.max_epochs
        gamma = self.gamma_atual((self.current_epoch * n + batch_idx) / (epocas_gamma * n))
        adv = self.perda_rpgan_d(d_real, d_fake)
        r1 = self.penalidade_r1(x_real, gamma)
        r2 = self.penalidade_r2(x_fake, gamma)
        ld = adv + r1 + r2
        opt_c.zero_grad()
        self.manual_backward(ld)
        opt_c.step()
        self.log('critic_loss', ld, on_step=False, on_epoch=True)
        self.log('r1', r1, on_step=False, on_epoch=True)
        self.log('r2', r2, on_step=False, on_epoch=True)
        self.log('gamma', gamma, on_step=False, on_epoch=True)

        self.untoggle_optimizer(opt_c)
        self.toggle_optimizer(opt_g)
        # Treina o gerador
        z = torch.randn(B, self.hparams.z_dim, device=self.device)
        x_fake = self.generator(z)
        d_fake = self.critic(x_fake)
        d_real = self.critic(x_real)
        lg = self.perda_rpgan_g(d_real, d_fake)
        opt_g.zero_grad()
        self.manual_backward(lg)
        opt_g.step()
        self.log('generator_loss',lg,on_epoch=True, on_step=False)
        self.untoggle_optimizer(opt_g)
        self._passo_schedulers()
    # Igual ao WGAN_GP ---------------------------------------------------------
    def forward(self, z):
        return self.generator(z)

    def configure_optimizers(self):
        optimizer_g = self.optimizer_g(self.generator.parameters(), **self.optimizer_g_kwargs)
        optimizer_c = self.optimizer_c(self.critic.parameters(), **self.optimizer_c_kwargs)
        schedulers = []
        if self.scheduler_g is not None:
            schedulers.append(self.scheduler_g(optimizer_g, **self.scheduler_g_kwargs))
        if self.scheduler_c is not None:
            schedulers.append(self.scheduler_c(optimizer_c, **self.scheduler_c_kwargs))
        if schedulers:
            return [optimizer_g, optimizer_c], schedulers
        return [optimizer_g, optimizer_c]

    def _passo_schedulers(self):
        # Antes ficava no fim do training_step do WGAN_GP; separado aqui num método.
        if self.trainer.is_last_batch:
            schedulers = self.lr_schedulers()
            if schedulers:
                for s in (schedulers if isinstance(schedulers, list) else [schedulers]):
                    s.step()

    def on_validation_epoch_start(self):
        self._val_real.clear()
        self._val_fake.clear()

    def validation_step(self, batch, batch_idx):
        data = batch[0]
        z = torch.randn(data.size(0), self.hparams.z_dim, device=self.device)
        fake_data = self(z)
        self._val_real.append(data.squeeze(1).cpu())
        self._val_fake.append(fake_data.squeeze(1).cpu())

    def on_validation_epoch_end(self):
        real = torch.cat(self._val_real).numpy()
        fake = torch.cat(self._val_fake).numpy()
        js_vals = calcular_js(real, fake, n_bins=N_BINS_DEFAULT)
        self.log('val_js_mean', float(np.mean(js_vals)), prog_bar=True)
        self._n_val = real.shape[0]

    def on_train_epoch_end(self):
        train_data = self.trainer.train_dataloader.dataset.tensors[0]
        n = min(self._n_val or train_data.size(0), train_data.size(0))
        real = train_data[torch.randperm(train_data.size(0))[:n]].squeeze(1).cpu().numpy()
        self.generator.eval()
        with torch.no_grad():
            fake = torch.cat([
                self(torch.randn(min(4096, n - i), self.hparams.z_dim, device=self.device)).squeeze(1).cpu()
                for i in range(0, n, 4096)]).numpy()
        self.generator.train()
        self.log('train_js_mean', float(np.mean(calcular_js(real, fake, n_bins=N_BINS_DEFAULT))), prog_bar=False)
