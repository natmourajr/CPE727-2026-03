"""Curvas de treino lidas do metrics.csv de cada checkpoint."""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from ..plot_config import FIGSIZE_GRID_TREINO, FIGSIZE_PADRAO
from .base import _finalizar


def carregar_metrica(pasta_checkpoint: str, metrica: str):
    """
    Lê uma métrica por época do metrics.csv salvo em pasta_checkpoint.
    Treino e validação são gravados em linhas separadas; agrupa por época.
    Retorna um array numpy, ou None se o treino não gravou essa métrica.
    """
    df = pd.read_csv(os.path.join(pasta_checkpoint, "metrics.csv")).groupby("epoch").mean()
    if metrica not in df.columns:
        return None
    return df[metrica].to_numpy()

def _loss_curve(ax, curva: np.ndarray, label: str, **kwargs):
    """Desenha uma curva por época no eixo recebido."""
    ax.plot(np.arange(len(curva)), curva, alpha=0.9, linewidth=1.5, label=label, **kwargs)

def _decorar_curvas(ax, titulo: str, ylabel: str):
    ax.set_title(titulo)
    ax.set_xlabel('Épocas')
    ax.set_ylabel(ylabel)
    # Épocas: números de 10 em 10 e traços de 5 em 5; treinos longos (> 100 épocas) de 50 em 50 e 10 em 10
    n_epocas = max((len(l.get_xdata()) for l in ax.get_lines()), default=0)
    passo = 10 if n_epocas <= 100 else 50
    ax.xaxis.set_major_locator(MultipleLocator(passo))
    ax.xaxis.set_minor_locator(MultipleLocator(passo // 2 if passo == 10 else 10))
    ax.legend()

def _finalizar_curvas(fig, ax, titulo: str, ylabel: str, save: bool, save_name: str):
    _decorar_curvas(ax, titulo, ylabel)
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def _plotar_curvas(curvas: list, nomes: list, titulo: str, ylabel: str, save: bool, save_name: str):
    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    for curva, nome in zip(curvas, nomes):
        if curva is not None:
            _loss_curve(ax, curva, nome)
    _finalizar_curvas(fig, ax, titulo, ylabel, save, save_name)

def plot_crit_losses(losses: list, nomes: list, save: bool = False, save_name: str = 'crit_losses'):
    """Uma curva de loss do crítico por item de losses (ver carregar_metrica)."""
    _plotar_curvas(losses, nomes, 'Critic Loss', 'Critic Loss (Wasserstein Est.)', save, save_name)

def plot_gen_losses(losses: list, nomes: list, save: bool = False, save_name: str = 'gen_losses'):
    """Uma curva de loss do gerador por item de losses (ver carregar_metrica)."""
    _plotar_curvas(losses, nomes, 'Generator Loss', 'Generator Loss', save, save_name)

def _curva_media(ax, curvas: list, label: str, cor, linestyle: str):
    """Média ± desvio padrão entre curvas de mesmo tamanho."""
    if len({len(c) for c in curvas}) > 1:
        raise ValueError(
            f"group=True exige curvas com o mesmo número de épocas; recebido {sorted({len(c) for c in curvas})}. "
            "Use group=False para treinos de durações diferentes."
        )
    matriz = np.array(curvas)
    media, desvio = matriz.mean(axis=0), matriz.std(axis=0, ddof=1) if len(curvas) > 1 else np.zeros(matriz.shape[1])
    epocas = np.arange(len(media))
    ax.plot(epocas, media, color=cor, linestyle=linestyle, linewidth=2, label=f'{label} (mean ± std, {len(curvas)} curvas)')
    ax.fill_between(epocas, media - desvio, media + desvio, color=cor, alpha=0.2)

def plot_js_treino(js_treino: list, nomes: list, js_val: list = None, group: bool = False,
                   save: bool = False, save_name: str = 'js_treino'):
    """
    JS média por anel ao longo das épocas: treino em linha cheia, validação (opcional) tracejada.
    Itens None (métrica não gravada no treino) não são plotados.

    group=False: uma curva por treino, mesma cor para treino e validação do mesmo treino.
    group=True:  uma curva de média ± desvio para o treino e outra para a validação
                 (ex.: folds da mesma configuração; exige mesmo número de épocas).
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    js_val = js_val if js_val is not None else [None] * len(js_treino)

    if group:
        cores = plt.get_cmap('tab10')
        treino = [c for c in js_treino if c is not None]
        val = [c for c in js_val if c is not None]
        if treino:
            _curva_media(ax, treino, 'Train', cores(0), '-')
        if val:
            _curva_media(ax, val, 'Validation', cores(1), '--')
    else:
        for idx, (treino, val, nome) in enumerate(zip(js_treino, js_val, nomes)):
            cor = plt.get_cmap('tab10')(idx % 10)
            if treino is not None:
                _loss_curve(ax, treino, f'{nome} (train)', color=cor)
            if val is not None:
                _loss_curve(ax, val, f'{nome} (val)', color=cor, linestyle='--')

    _finalizar_curvas(fig, ax, 'Jensen-Shannon', 'JS média por anel', save, save_name)


# Métricas que o R3GAN grava no metrics.csv (models/R3GAN.py): coluna, título, rótulo do eixo y
METRICAS_R3GAN = [
    ('critic_loss',    'Critic Loss',    'RpGAN + R1 + R2'),
    ('generator_loss', 'Generator Loss', 'RpGAN (gerador)'),
    ('r1',             'R1 (reais)',     r'$\gamma/2 \cdot \|\nabla D(x_{real})\|^2$'),
    ('r2',             'R2 (falsos)',    r'$\gamma/2 \cdot \|\nabla D(x_{fake})\|^2$'),
    ('gamma',          'Gamma',          r'$\gamma$ (decaimento cosseno)'),
]

def _plotar_painel(pastas: list, nomes: list, metricas: list, titulo: str, group: bool,
                   save: bool, save_name: str):
    """
    Grid de 3 colunas (2 linhas, mais uma por grupo extra de 3 métricas) com uma métrica por
    subplot, lidas do metrics.csv de cada pasta (ver carregar_metrica).
    Cada item de metricas é (coluna, título, rótulo do eixo y), opcionalmente seguido de coluna_val
    (validação tracejada no mesmo subplot; None se não houver) e da escala do eixo y ('linear' ou 'log').
    Pastas que não gravaram uma métrica são ignoradas naquele subplot.
    """
    n_linhas = max(2, -(-len(metricas) // 3))
    largura, altura = FIGSIZE_GRID_TREINO  # tamanho do grid 2x3; cresce em altura por linha extra
    fig, axes = plt.subplots(n_linhas, 3, figsize=(largura, altura * n_linhas / 2))
    axes = axes.ravel()
    cores = plt.get_cmap('tab10')

    for ax, (metrica, titulo_ax, ylabel, *resto) in zip(axes, metricas):
        coluna_val = resto[0] if resto else None
        escala = resto[1] if len(resto) > 1 else 'linear'
        series = [(metrica, 'Train' if coluna_val else titulo_ax, '-', 0)]
        if coluna_val:
            series.append((coluna_val, 'Validation', '--', 1))
        for coluna, rotulo, estilo, idx_cor in series:
            curvas = [carregar_metrica(p, coluna) for p in pastas]
            if group:
                validas = [c for c in curvas if c is not None]
                if validas:
                    _curva_media(ax, validas, rotulo, cores(idx_cor), estilo)
            else:
                for idx, (curva, nome) in enumerate(zip(curvas, nomes)):
                    if curva is not None:
                        sufixo = f' ({rotulo.lower()})' if coluna_val else ''
                        _loss_curve(ax, curva, f'{nome}{sufixo}', color=cores(idx % 10), linestyle=estilo)
        ax.set_yscale(escala)
        _decorar_curvas(ax, titulo_ax, ylabel)

    for ax in axes[len(metricas):]:
        ax.set_visible(False)
    fig.suptitle(titulo)
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plot_losses_r3gan(pastas: list, nomes: list, group: bool = False,
                      save: bool = False, save_name: str = 'losses_r3gan'):
    """
    Painel com todas as métricas de treino do R3GAN (METRICAS_R3GAN), um subplot por métrica,
    lidas do metrics.csv de cada pasta em pastas (ver carregar_metrica).

    group=False: uma curva por treino (ex.: um fold por curva).
    group=True:  média ± desvio entre os treinos (exige mesmo número de épocas).
    Pastas que não gravaram uma métrica são ignoradas naquele subplot.
    """
    _plotar_painel(pastas, nomes, METRICAS_R3GAN, 'R3GAN: curvas de treino', group, save, save_name)


# Métricas que o BVAE grava no metrics.csv (models/BVAE.py): coluna de treino, título,
# rótulo do eixo y, coluna de validação correspondente (None se não houver) e escala do eixo y.
# Só o KL em log (cai de ~50 para ~5). Loss e ELBO em linear: com sigma aprendido a NLL fica
# negativa e a escala log não os representa.
METRICAS_BVAE = [
    ('train_loss',  'Loss total',     r'recon + $\beta \cdot$ KL'),
    ('train_recon', 'Reconstrução',   r'NLL do decoder ($\frac{1}{2}\|\hat{x} - x\|^2$ se $\sigma = 1$)', 'val_recon'),
    ('train_kl',    'KL',             r'KL$(q(z|x) \,\|\, \mathcal{N}(0, I))$', 'val_kl', 'log'),
    ('val_elbo',    'ELBO negativo (validação)', r'recon + KL ($\beta = 1$)'),
    ('beta',        'Beta',           r'$\beta$ (warmup linear)'),
    ('lr',          'Learning rate',  'lr'),
    # Gravadas desde o sigma_decoder: com sigma aprendido, 'Reconstrução' é a NLL e o MSE é que
    # compara treinos; com sigma fixo, MSE = Reconstrução (treinos antigos não têm train_mse).
    ('train_mse',   'MSE',            r'$\frac{1}{2}\|\hat{x} - x\|^2$', 'val_mse'),
    ('sigma_medio', 'σ do decoder',   r'$\sigma$ (média)'),
]

def plot_losses_bvae(pastas: list, nomes: list, group: bool = False,
                     save: bool = False, save_name: str = 'losses_bvae'):
    """
    Painel com as métricas de treino do BVAE (METRICAS_BVAE), um subplot por métrica, lidas do
    metrics.csv de cada pasta em pastas (ver carregar_metrica). Reconstrução e KL mostram treino
    (linha cheia) e validação (tracejada).

    group=False: uma curva por treino (ex.: um fold por curva), mesma cor para treino e validação.
    group=True:  média ± desvio entre os treinos (exige mesmo número de épocas).
    """
    _plotar_painel(pastas, nomes, METRICAS_BVAE, 'β-VAE: curvas de treino', group, save, save_name)
