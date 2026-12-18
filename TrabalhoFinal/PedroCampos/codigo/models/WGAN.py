import os
from sched import scheduler
import torch
import torch.nn as nn
import pytorch_lightning as L
import numpy as np
import config as cfg
from analise.stats import calcular_js
from analise.plot_config import N_BINS_DEFAULT

class Critic(nn.Module):
    def __init__(self, num_channels=64):
        super().__init__()
        
        self.intern_layers = nn.Sequential(
            self.make_dense_layer(1, num_channels),
            self.make_dense_layer(num_channels, num_channels * 2),
            self.make_dense_layer(num_channels * 2, num_channels * 4),
            self.make_dense_layer(num_channels * 4, num_channels * 8)
        )
        
        self.final_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear((num_channels * 8) * 7, 1)
        )

    def make_dense_layer(self, in_features, out_features, kernel_size=3, stride=2, padding=1):
        return nn.Sequential(
            nn.Conv1d(in_features, out_features, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        # O formato de entrada esperado é (Batch, 1, 100), onde 1 é o número de canais e 100 é o comprimento da sequência.
        # (Batch, 1, 100) ---> (Batch, num_channels, 50) ---> (Batch, num_channels * 2, 25) ---> (Batch, num_channels * 4, 13) ---> (Batch, num_channels * 8, 7)
        x = self.intern_layers(x)
        # (Batch, num_channels * 8, 7) ---> (Batch, 1)
        x = self.final_layer(x)
        return x

class Generator(nn.Module):
    def __init__(self, z_dim=100, num_channels=64):
        super().__init__()
        self.num_channels = num_channels
        
        self.first_layer = nn.Sequential(
            nn.Linear(z_dim, (num_channels * 8) * 25),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.interm_layers = nn.Sequential(
            self.make_up_layer(num_channels * 8, num_channels * 4),
            self.make_up_layer(num_channels * 4, num_channels * 2),
            self.make_conv_layer(num_channels * 2, num_channels)
        )
        # Não usar BatchNorm na última camada do gerador,
        # pois isso pode introduzir artefatos indesejados na saída.
        self.final_layer = nn.Conv1d(
            in_channels=num_channels, 
            out_channels=1, 
            kernel_size=3, 
            stride=1, 
            padding=1
        )

    def make_up_layer(self, in_features, out_features):
        # Transformação de Shape:
        # 1. Upsample: Dobra exclusivamente o comprimento espacial (Nearest Neighbor).
        #    [Batch, in_features, L] ---> [Batch, in_features, L * 2]
        # 2. Conv1d: Altera a profundidade de extração (canais). 
        #    O conjunto (kernel=3, stride=1, padding=1) atua como uma janela deslizante neutra,
        #    preservando o comprimento espacial recém-expandido.
        # Shape Final: [Batch, out_features, L * 2]
        return nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv1d(in_features, out_features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(out_features),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def make_conv_layer(self, in_features, out_features):
        # Transformação de Shape:
        # Atua estritamente no refinamento dos filtros (canais), sem expansão geométrica.
        # Como a fórmula da dimensão de saída da Conv1d é: L_out = ((L_in + 2*padding - kernel) / stride) + 1
        # Temos: L_out = ((L + 2*1 - 3) / 1) + 1 = L
        # Shape Final: [Batch, out_features, L]
        return nn.Sequential(
            nn.Conv1d(in_features, out_features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(out_features),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, z):
        # (Batch, z_dim) ---> (Batch, (num_channels * 8) * 25)
        x = self.first_layer(z)
        # (Batch, (num_channels * 8) * 25) ---> (Batch, num_channels * 8 * 25)
        x = x.view(x.shape[0], self.num_channels * 8, 25)
        # (Batch, num_channels * 8, 25) ---> (Batch, num_channels * 4, 50) ---> (Batch, num_channels * 2, 100)
        x = self.interm_layers(x)
        # (Batch, num_channels * 2, 100) ---> (Batch, 1, 100)
        x = self.final_layer(x)
        # O método squeeze(1) remove a dimensão do canal (1) para obter a forma final (Batch, 100), que é o formato esperado para os dados de saída.
        return x

def init_weights(m):
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity='leaky_relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0)

class WGAN_GP(L.LightningModule):
    def __init__(
        self,
        generator,
        critic,
        optimizer_g=None,
        optimizer_c=None,
        optimizer_g_kwargs=None,
        optimizer_c_kwargs=None,
        scheduler_g=None,
        scheduler_c=None,
        scheduler_g_kwargs=None,
        scheduler_c_kwargs=None,
        z_dim: int = 100,
        lrg: float = 2e-4,
        lrc: float = 2e-4,
        b1: float = 0.0,
        b2: float = 0.9,
        max_epochs: int = 500,
        n_critic: int = 1,
        lambda_gp: float = 10.0,
    ):
        super().__init__()
        self.automatic_optimization = False
        self.save_hyperparameters(ignore=[
            'generator', 'critic',
            'optimizer_g', 'optimizer_c', 'optimizer',
            'scheduler_g', 'scheduler_c', 'scheduler'
        ])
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

    def forward(self, z):
        return self.generator(z)

    def compute_gradient_penalty(self, real_samples, fake_samples):
        """
        Calcula a penalidade de gradiente (Gradient Penalty) para impor a restrição 1-Lipschitz.

        Na formulação da WGAN-GP, o Crítico precisa operar como uma função 1-Lipschitz para 
        que sua Loss seja uma estimativa matematicamente válida da Distância de Wasserstein. 
        Este método garante essa restrição forçando a norma L2 dos gradientes do Crítico 
        em relação às entradas a gravitar em torno de 1. O cálculo é feito sobre uma 
        distribuição de amostras interpoladas aleatoriamente entre os eventos 
        reais e gerados .

        Args:
            real_samples (torch.Tensor): Lote de amostras físicas reais do detector.
                Formato esperado: [Batch, 1, 100].
            fake_samples (torch.Tensor): Lote de amostras sintéticas criadas pelo Gerador.
                Formato esperado: [Batch, 1, 100].

        Returns:
            torch.Tensor: Valor escalar da penalidade final, já multiplicada pelo 
            peso (lambda_gp), pronta para ser somada à função de custo do Crítico.
        """
        alpha = torch.rand((real_samples.size(0), 1, 1), device=self.device)
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        
        d_interpolates = self.critic(interpolates)
        fake = torch.ones((real_samples.size(0), 1), device=self.device)
        
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * self.hparams.lambda_gp
        return gradient_penalty

    def configure_optimizers(self):
        opt_g = self.optimizer_g(self.generator.parameters(), **self.optimizer_g_kwargs)
        opt_c = self.optimizer_c(self.critic.parameters(), **self.optimizer_c_kwargs)

        schedulers = []
        if self.scheduler_g is not None:
            schedulers.append(self.scheduler_g(opt_g, **self.scheduler_g_kwargs))
        if self.scheduler_c is not None:
            schedulers.append(self.scheduler_c(opt_c, **self.scheduler_c_kwargs))

        if schedulers:
            return [opt_g, opt_c], schedulers

        return [opt_g, opt_c]

    def training_step(self, batch, batch_idx):
        data = batch[0]
        opt_g, opt_c = self.optimizers()

        self.toggle_optimizer(opt_c)
        opt_c.zero_grad()
        
        z = torch.randn(data.size(0), self.hparams.z_dim, device=self.device)
        fake_data = self(z)

        real_pred = self.critic(data)
        fake_pred = self.critic(fake_data.detach())
        gp = self.compute_gradient_penalty(data, fake_data.detach())

        c_loss = -torch.mean(real_pred) + torch.mean(fake_pred) + gp

        self.manual_backward(c_loss)
        opt_c.step()
        self.untoggle_optimizer(opt_c)
        
        self.log('critic_loss', c_loss, on_step=False, on_epoch=True, prog_bar=True)
        # Each n_critic epochs, we update the generator.
        if batch_idx % self.hparams.n_critic == 0:
            self.toggle_optimizer(opt_g)
            opt_g.zero_grad()
            
            z = torch.randn(data.size(0), self.hparams.z_dim, device=self.device)
            fake_data = self(z)
            fake_pred = self.critic(fake_data)

            g_loss = -torch.mean(fake_pred)

            self.manual_backward(g_loss)
            opt_g.step()
            self.untoggle_optimizer(opt_g)
            
            self.log('generator_loss', g_loss, on_step=False, on_epoch=True, prog_bar=True)

        self.log('lr_g', opt_g.param_groups[0]['lr'], on_step=False, on_epoch=True, prog_bar=False)
        self.log('lr_c', opt_c.param_groups[0]['lr'], on_step=False, on_epoch=True, prog_bar=False)

        if self.trainer.is_last_batch:
            schedulers = self.lr_schedulers()
            if schedulers:
                if isinstance(schedulers, list):
                    for s in schedulers:
                        s.step()
                else:
                    schedulers.step()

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


