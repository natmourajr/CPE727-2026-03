"""Testes de aderência por anel: chi2, Kolmogorov-Smirnov e Anderson-Darling."""
import numpy as np
import matplotlib.pyplot as plt

from ..plot_config import target_color
from ..stats import calcular_chi2, calcular_ks_p, calcular_ad_p
from .base import _finalizar, _frame_barras, _titulo_barras

ALPHA = 0.05


def _plotar_p_valor(p_valores: np.ndarray, titulo: str, save: bool, save_name: str, target: int):
    """Barras do p-valor por anel: cinza se p < ALPHA, na cor do target caso contrário."""
    cores = target_color(target)
    p_valores = np.asarray(p_valores)
    fig, ax, x = _frame_barras(len(p_valores))

    aprovados = p_valores >= ALPHA
    if np.any(aprovados):
        ax.bar(x[aprovados], p_valores[aprovados], color=cores['preenchimento'], edgecolor=cores['linha'],
               alpha=0.8, label=f'Passed: {100.0 * np.mean(aprovados):.1f}%')
    if np.any(~aprovados):
        ax.bar(x[~aprovados], p_valores[~aprovados], color='gray', edgecolor='dimgray', alpha=0.8, label='Failed')
    ax.axhline(y=ALPHA, color=cores['referencia'], linestyle='--', alpha=0.7,
               label=rf'Significance Level ($\alpha$={ALPHA})')

    ax.set_ylim(0, max(0.15, float(np.max(p_valores)) + 0.02))
    ax.set_ylabel('p-value')
    _titulo_barras(ax, titulo)
    ax.legend()
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_chi2(real_matrix: np.ndarray, fake_matrix: np.ndarray, n_bins=None, bin_method='quantile_pooled',
                save: bool = False, save_name: str = 'chi2', target: int = 1):
    """Barras de chi2/dof por anel, com linhas em 1, 1.5 e 2."""
    cores = target_color(target)
    chi2_reduzido, _ = calcular_chi2(real_matrix, fake_matrix, n_bins, bin_method)

    fig, ax, x = _frame_barras(len(chi2_reduzido))
    ax.bar(x, chi2_reduzido, color=cores['preenchimento'], edgecolor=cores['linha'], alpha=0.8, label='Chi2 Test')
    for valor, cor in [(1, 'green'), (1.5, 'yellow'), (2, cores['referencia'])]:
        ax.axhline(y=valor, color=cor, linestyle='--', alpha=0.7, label=rf'$\chi^2$/dof = {valor}')
    ax.set_ylim(0, 6)
    ax.set_ylabel(r'$\chi^2$/dof')
    _titulo_barras(ax, r'$\chi^2$/dof by Ring')
    ax.legend()
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plot_chi2_p(real_matrix: np.ndarray, fake_matrix: np.ndarray, n_bins=None, bin_method='quantile_pooled',
                save: bool = False, save_name: str = 'chi2_p', target: int = 1):
    """p-valor do teste chi2 por anel."""
    _, p_valores = calcular_chi2(real_matrix, fake_matrix, n_bins, bin_method)
    _plotar_p_valor(p_valores, 'Chi2 Test p-value by Ring', save, save_name, target)

def plotar_ks(real_matrix: np.ndarray, fake_matrix: np.ndarray, save: bool = False, save_name: str = 'ks',
              target: int = 1):
    """p-valor do teste Kolmogorov-Smirnov por anel."""
    _plotar_p_valor(calcular_ks_p(real_matrix, fake_matrix), 'KS Test p-value by Ring', save, save_name, target)

def plotar_ad(real_matrix: np.ndarray, fake_matrix: np.ndarray, save: bool = False, save_name: str = 'ad',
              target: int = 1):
    """p-valor do teste Anderson-Darling k-sample por anel."""
    _plotar_p_valor(calcular_ad_p(real_matrix, fake_matrix), 'Anderson-Darling Test p-value by Ring',
                    save, save_name, target)
