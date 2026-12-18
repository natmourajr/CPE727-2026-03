"""Distâncias entre distribuições por anel: KL, Jensen-Shannon e Wasserstein."""
import numpy as np

from ..plot_config import COR_SINT_VERDE, target_color
from ..stats import calcular_kl, calcular_js, calcular_wd
from .base import ESCALA_JS, _finalizar, _frame_barras, _titulo_barras


def _plotar_barras(valores, ylabel: str, titulo: str, y_lim, save: bool, save_name: str, target: int):
    cores = target_color(target)
    fig, ax, x = _frame_barras(len(valores))
    ax.bar(x, valores, color=cores['preenchimento'], edgecolor=cores['linha'], alpha=0.8)
    if y_lim is not None:
        ax.set_ylim(0, y_lim)
    ax.set_ylabel(ylabel)
    _titulo_barras(ax, titulo)
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_kl(real_matrix: np.ndarray, fake_matrix: np.ndarray, save: bool = False, save_name: str = 'kl',
              target: int = 1):
    """Divergência Kullback-Leibler por anel."""
    _plotar_barras(calcular_kl(real_matrix, fake_matrix), 'KL Divergence (bits/nat)', 'KL Divergence by Ring',
                   None, save, save_name, target)

def plotar_wd(real_matrix: np.ndarray, fake_matrix: np.ndarray, save: bool = False, save_name: str = 'wd',
              target: int = 1):
    """Distância de Wasserstein por anel."""
    _plotar_barras(calcular_wd(real_matrix, fake_matrix), 'Wasserstein Distance', 'Wasserstein Distance by Ring',
                   None, save, save_name, target)

def plotar_js(real_matrix: np.ndarray, fake_matrix: np.ndarray, y_lim: int = 100, save: bool = False,
              save_name: str = 'js', target: int = 1):
    """Distância de Jensen-Shannon por anel, em % de sqrt(ln 2)."""
    _plotar_barras(np.array(calcular_js(real_matrix, fake_matrix)) * ESCALA_JS, 'Jensen-Shannon Discrepancy (%)',
                   'Jensen-Shannon Distance by Ring (%)', y_lim, save, save_name, target)


def _plotar_comparado(vals_real, vals_sint, ylabel: str, titulo: str, y_lim, save: bool, save_name: str, target: int):
    """Barras sobrepostas: real treino × real val (referência) e real treino × sintético val."""
    fig, ax, x = _frame_barras()
    ax.bar(x, vals_sint, color=COR_SINT_VERDE, alpha=0.7, label='Real train × Synthetic val')
    ax.bar(x, vals_real, color=target_color(target)['preenchimento'], alpha=0.7, label='Real train × Real val')
    ax.legend(loc='upper right')
    if y_lim is not None:
        ax.set_ylim(0, y_lim)
    ax.set_ylabel(ylabel)
    _titulo_barras(ax, titulo)
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_js_comparado(real_treino: np.ndarray, real_val: np.ndarray, sint_val: np.ndarray, y_lim: int = 100,
                        save: bool = False, save_name: str = 'js_comparado', target: int = 1):
    """Jensen-Shannon por anel (% de sqrt(ln 2)): real treino × real val e real treino × sintético val."""
    _plotar_comparado(np.array(calcular_js(real_treino, real_val)) * ESCALA_JS,
                      np.array(calcular_js(real_treino, sint_val)) * ESCALA_JS,
                      'Jensen-Shannon Discrepancy (%)', 'Jensen-Shannon Distance by Ring (%)',
                      y_lim, save, save_name, target)

def plotar_wd_comparado(real_treino: np.ndarray, real_val: np.ndarray, sint_val: np.ndarray,
                        save: bool = False, save_name: str = 'wd_comparado', target: int = 1):
    """Wasserstein por anel: real treino × real val e real treino × sintético val."""
    _plotar_comparado(calcular_wd(real_treino, real_val), calcular_wd(real_treino, sint_val),
                      'Wasserstein Distance', 'Wasserstein Distance by Ring', None, save, save_name, target)
