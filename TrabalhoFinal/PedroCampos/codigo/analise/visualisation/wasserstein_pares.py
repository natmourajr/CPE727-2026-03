"""Distâncias de Wasserstein entre pares de eventos (saída de analise/calc_wass_pairs.py)."""
import numpy as np
import matplotlib.pyplot as plt

from ..plot_config import COR_REAL, FIGSIZE_PADRAO, FIGSIZE_LADO_A_LADO, target_color
from .base import _finalizar


def _range_comum(*distancias) -> tuple:
    """Range comum, para que bins e eixos fiquem comparáveis."""
    return min(d.min() for d in distancias), max(d.max() for d in distancias)

def _rotulo_y(density: bool) -> str:
    return "Density (log scale)" if density else "Count (log scale)"

def plot_wasserstein_distances(
    real_vs_real: np.ndarray,
    real_vs_synthetic: np.ndarray,
    synthetic_vs_synthetic: np.ndarray,
    bins: int = 100,
    density: bool = False,
    title: str = "Wasserstein Distances Distribution",
    save: bool = False,
    save_name: str = 'wasserstein_distances',
    target: int = 1
) -> None:
    """
    Dois histogramas lado a lado:
      1. Real × Real (preenchimento) vs Real × Sintético (contorno)
      2. Sintético × Sintético (preenchimento) vs Real × Sintético (contorno)
    """
    hist_range = _range_comum(real_vs_real, real_vs_synthetic, synthetic_vs_synthetic)
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_LADO_A_LADO, sharey=True)
    fig.suptitle(title)

    paineis = [
        (real_vs_real, target_color(target)['preenchimento'], "Real × Real"),
        (synthetic_vs_synthetic, 'green', "Synthetic × Synthetic"),
    ]
    for ax, (preenchido, cor, label) in zip(axes, paineis):
        ax.hist(preenchido, bins=bins, range=hist_range, density=density, alpha=0.7, color=cor, label=label)
        ax.hist(real_vs_synthetic, bins=bins, range=hist_range, density=density, histtype="step", linewidth=2,
                color=COR_REAL, label="Real × Synthetic")
        ax.set_title(f"{label} vs Real × Synthetic")
        ax.set_xlabel("Wasserstein Distance")
        ax.set_yscale("log")
        ax.legend()
    axes[0].set_ylabel(_rotulo_y(density))

    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plot_wasserstein_combined_histogram(
    real_vs_real: np.ndarray,
    real_vs_synthetic: np.ndarray,
    synthetic_vs_synthetic: np.ndarray,
    bins: int = 100,
    density: bool = False,
    title: str = "Wasserstein Distances Distribution (Overlapped)",
    color_real_real: str = None,
    color_synthetic_synthetic: str = "lightgreen",
    color_contour: str = COR_REAL,
    figsize: tuple = FIGSIZE_PADRAO,
    save: bool = False,
    save_name: str = 'wasserstein_combined_histogram',
    target: int = 1
) -> None:
    """
    As três distribuições num único histograma sobreposto:
      - Real × Real: preenchimento (padrão: preenchimento da paleta do target)
      - Sintético × Sintético: preenchimento (padrão lightgreen)
      - Real × Sintético: contorno em step (padrão preto)
    """
    if color_real_real is None:
        color_real_real = target_color(target)['preenchimento']
    hist_range = _range_comum(real_vs_real, real_vs_synthetic, synthetic_vs_synthetic)

    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(real_vs_real, bins=bins, range=hist_range, density=density, alpha=0.5, color=color_real_real,
            label="Real × Real")
    ax.hist(synthetic_vs_synthetic, bins=bins, range=hist_range, density=density, alpha=0.5,
            color=color_synthetic_synthetic, label="Synthetic × Synthetic")
    ax.hist(real_vs_synthetic, bins=bins, range=hist_range, density=density, histtype="step", linewidth=2,
            color=color_contour, label="Real × Synthetic")
    ax.set_title(title)
    ax.set_xlabel("Wasserstein Distance")
    ax.set_ylabel(_rotulo_y(density))
    ax.set_yscale("log")
    ax.legend()

    fig.tight_layout()
    _finalizar(fig, save, save_name)
