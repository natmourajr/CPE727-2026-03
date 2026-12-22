"""Matrizes de correlação: Real, Real - Synthetic e Synthetic."""
import numpy as np
import matplotlib.pyplot as plt
import mplhep as mh

from ..plot_config import REGIOES_CALORIMETRO, FIGSIZE_CORRELACAO
from ..stats import calcular_correlacao, calcular_correlacao_camadas
from .base import N_ANEIS, _finalizar


def _paineis_correlacao(corr_real: np.ndarray, corr_fake: np.ndarray, prefixo: str = "") -> list:
    return [(corr_real, f"{prefixo}Real"),
            (corr_real - corr_fake, f"{prefixo}Real - Synthetic"),
            (corr_fake, f"{prefixo}Synthetic")]

def _linha_correlacao_aneis(axes, corr_real: np.ndarray, corr_fake: np.ndarray, prefixo: str = ""):
    """Desenha as três matrizes 100x100 nos três eixos de `axes`."""
    bordas = np.arange(0.5, N_ANEIS + 1.5)
    for ax, (matriz, titulo) in zip(axes, _paineis_correlacao(corr_real, corr_fake, prefixo)):
        mh.hist2dplot(matriz, xbins=bordas, ybins=bordas, ax=ax, cmap="RdBu_r",
                      norm=plt.Normalize(-1.0, 1.0), flow="none")
        ax.set_title(titulo)
        ax.set_xlabel("Ring Index")
        ax.set_ylabel("Ring Index")
        for _, inicio, _fim in REGIOES_CALORIMETRO[1:]:
            ax.axvline(inicio + 0.5, color="black", linewidth=0.6, alpha=0.5)
            ax.axhline(inicio + 0.5, color="black", linewidth=0.6, alpha=0.5)

def _linha_correlacao_camadas(axes, corr_real: np.ndarray, corr_fake: np.ndarray, prefixo: str = ""):
    """Desenha as três matrizes 7x7 nos três eixos de `axes`."""
    camadas = [nome for nome, _, _ in REGIOES_CALORIMETRO]
    bordas = np.arange(len(camadas) + 1) - 0.5
    for ax, (matriz, titulo) in zip(axes, _paineis_correlacao(corr_real, corr_fake, prefixo)):
        mh.hist2dplot(matriz, xbins=bordas, ybins=bordas, ax=ax, cmap="RdBu_r",
                      norm=plt.Normalize(-1.0, 1.0), labels=True, labels_round=2,
                      labels_fontsize=13, flow="none")
        ax.set_xticks(range(len(camadas)), camadas)
        ax.set_yticks(range(len(camadas)), camadas)
        ax.minorticks_off()
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(titulo)

def plotar_correlacao(real_matrix: np.ndarray, fake_matrix: np.ndarray, corr: str = "spearman",
                      save: bool = False, save_name: str = 'correlacao'):
    """Correlação entre os 100 anéis."""
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_CORRELACAO)
    _linha_correlacao_aneis(axes, calcular_correlacao(real_matrix, corr), calcular_correlacao(fake_matrix, corr))
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_correlacao_camadas(real_matrix: np.ndarray, fake_matrix: np.ndarray, corr: str = "spearman",
                              save: bool = False, save_name: str = 'correlacao_camadas'):
    """Correlação entre as energias das camadas."""
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_CORRELACAO)
    _linha_correlacao_camadas(axes, calcular_correlacao_camadas(real_matrix, corr),
                              calcular_correlacao_camadas(fake_matrix, corr))
    fig.tight_layout()
    _finalizar(fig, save, save_name)
