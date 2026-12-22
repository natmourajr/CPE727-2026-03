"""Soma da energia total (soma dos 100 anéis): real × sintético, por fold."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..plot_config import ALPHA_STEP_KFOLD, COR_REAL, FIGSIZE_PADRAO, target_color
from ..visualisation.base import _finalizar


def calcular_soma_energia(matrix: np.ndarray) -> np.ndarray:
    """Soma dos anéis de cada evento (array 1D). Nos reais normalizados por energia vale 1."""
    return matrix.sum(axis=1)

def resumo_soma_energia_kfold(reais: list, fakes: list, alvo: float = 1.0, tol: float = 1e-2) -> pd.DataFrame:
    """
    Estatísticas da soma da energia por fold, real (validação) × sintético.

    Colunas: média, desvio, mínimo e máximo da soma (real e sintético), o maior desvio
    absoluto do sintético em relação a `alvo` e a fração de eventos sintéticos com
    |soma − alvo| < tol. A última linha, "média", é a média entre folds.
    """
    linhas = []
    for fold, (real, fake) in enumerate(zip(reais, fakes)):
        s_real, s_fake = calcular_soma_energia(real), calcular_soma_energia(fake)
        desvio = np.abs(s_fake - alvo)
        linhas.append({
            'fold': fold,
            'real_media': s_real.mean(), 'real_desvio': s_real.std(),
            'real_min': s_real.min(), 'real_max': s_real.max(),
            'sint_media': s_fake.mean(), 'sint_desvio': s_fake.std(),
            'sint_min': s_fake.min(), 'sint_max': s_fake.max(),
            'sint_max_|soma-alvo|': desvio.max(),
            f'sint_frac_<{tol:g}': (desvio < tol).mean(),
        })
    df = pd.DataFrame(linhas).set_index('fold')
    df.loc['média'] = df.mean()
    return df

def plotar_soma_energia_kfold(reais: list, fakes: list, alvo: float = 1.0, bins: int = 100,
                              save: bool = False, save_name: str = 'soma_energia_kfold', target: int = 1):
    """
    Histograma da soma da energia dos sintéticos, um step por fold. Os reais são normalizados
    e somam `alvo` (um pico), então aparecem como a faixa [min, max] entre folds e a linha do alvo.
    O eixo x é limitado aos percentis 0,1 e 99,9 dos sintéticos (e inclui o alvo).
    """
    cores = target_color(target)
    s_reais = [calcular_soma_energia(r) for r in reais]
    s_fakes = [calcular_soma_energia(f) for f in fakes]

    todos = np.concatenate(s_fakes)
    inicio, fim = np.percentile(todos, [0.1, 99.9])
    inicio, fim = min(inicio, alvo), max(fim, alvo)
    margem = 0.05 * (fim - inicio) or 1e-6
    bordas = np.linspace(inicio - margem, fim + margem, bins + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    for s in s_fakes:
        dens, _ = np.histogram(s, bins=bordas, density=True)
        ax.stairs(dens, bordas, color=COR_REAL, linewidth=1.5, alpha=ALPHA_STEP_KFOLD)
    ax.plot([], [], color=COR_REAL, linewidth=1.5, label=f'Synthetic ({len(fakes)} folds)')

    r_min, r_max = min(s.min() for s in s_reais), max(s.max() for s in s_reais)
    ax.axvspan(r_min, r_max, color=cores['preenchimento'], alpha=0.4,
               label=f'Real val: [{r_min:.6g}, {r_max:.6g}]')
    ax.axvline(alvo, color=cores['referencia'], linestyle='--', label=f'Target = {alvo:g}')

    ax.set_title(f'Total Energy (sum of the rings) — {len(reais)} folds')
    ax.set_xlabel('Sum of the rings')
    ax.set_ylabel('Density')
    ax.legend(loc='upper left')
    fig.tight_layout()
    _finalizar(fig, save, save_name)
