"""Modelos da tabela do trabalho final. Todos recebem os 100 anéis normalizados e devolvem um logit."""
from __future__ import annotations

import torch
from torch import nn


def mlp(sizes, dropout=0.0, batchnorm=False, act=nn.ReLU):
    layers = []
    for i in range(len(sizes) - 2):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if batchnorm:
            layers.append(nn.BatchNorm1d(sizes[i + 1]))
        layers.append(act())
        if dropout:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class Classifier(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).squeeze(-1)


def baseline(n_in=100):
    """Reprodução do v0 do Micael: 1 camada escondida, 5 neurônios ReLU (tese p. 88–89)."""
    return Classifier(mlp([n_in, 5, 1]))


def deep(n_in=100):
    """DeepNN: 3 camadas escondidas, sem regularização explícita."""
    return Classifier(mlp([n_in, 128, 64, 32, 1]))


def deep_reg(n_in=100):
    """DeepNN + regularização: mesma arquitetura com BatchNorm e dropout (o weight decay fica no otimizador)."""
    return Classifier(mlp([n_in, 128, 64, 32, 1], dropout=0.3, batchnorm=True))


class AutoEncoder(nn.Module):
    def __init__(self, n_in=100, latent=8, hidden=(64, 32)):
        """hidden: larguras do encoder; o decoder usa as mesmas, em ordem inversa (grid search)."""
        super().__init__()
        self.encoder = mlp([n_in, *hidden, latent])
        self.decoder = mlp([latent, *reversed(hidden), n_in])

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AEClassifier(nn.Module):
    """Encoder pré-treinado (não supervisionado) + classificador pequeno sobre o espaço latente."""

    def __init__(self, ae: AutoEncoder, latent=8, freeze=True, head=(16,)):
        super().__init__()
        self.encoder = ae.encoder
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        self.head = mlp([latent, *head, 1])

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


MODELS = {"baseline": baseline, "deep": deep, "deep_reg": deep_reg}
# Variantes do AutoEncoder + Classificador: nome → (tamanho do resumo, encoder congelado?).
AE_VARIANTS = {"ae": (8, True), "ae32": (32, True), "ae_ft": (8, False), "ae32_ft": (32, False)}
# Hiperparâmetros de treino por modelo (weight decay = regularização L2).
TRAIN_CFG = {
    "ae32": {"lr": 1e-3, "weight_decay": 0.0},
    "ae_ft": {"lr": 1e-3, "weight_decay": 0.0},
    "ae32_ft": {"lr": 1e-3, "weight_decay": 0.0},
    "baseline": {"lr": 1e-3, "weight_decay": 0.0},
    "deep": {"lr": 1e-3, "weight_decay": 0.0},
    "deep_reg": {"lr": 1e-3, "weight_decay": 1e-4},
    "ae": {"lr": 1e-3, "weight_decay": 0.0},
}


@torch.no_grad()
def predict(model, X, batch=8192):
    model.eval()
    out = [torch.sigmoid(model(torch.as_tensor(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()
