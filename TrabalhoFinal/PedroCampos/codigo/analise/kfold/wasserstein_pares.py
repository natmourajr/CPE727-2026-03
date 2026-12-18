"""Distâncias de Wasserstein entre pares de eventos (saída de analise/calc_wass_pairs.py)."""
import os

import numpy as np
import matplotlib.pyplot as plt

from ..plot_config import COR_REAL, FIGSIZE_GRID_PARES, target_color
from ..visualisation.base import _finalizar

COMPARACOES_WASS = ("real_vs_real", "real_vs_synthetic", "synthetic_vs_synthetic")


def _carregar_wass_pairs(pasta_wass: str, fold: int, nome: str) -> np.ndarray:
    return np.load(os.path.join(pasta_wass, f"fold_{fold:02d}", f"{nome}.npy"), mmap_mode="r")

def calcular_hist_wass_pairs(pasta_wass: str, folds: list, fold_ref: int = 0,
                             bins: int = 100, folga: float = 0.05, x_max: float = None):
    """
    Porcentagem de pares por bin, para cada comparação em cada fold, com bins comuns.

    O range dos bins é (0, x_max) quando x_max é dado; senão, (0, (1 + folga) * máximo)
    do fold_ref, sobre as três comparações. Valores acima do limite ficam fora dos bins:
    a quantidade é impressa, e a porcentagem é calculada só sobre os valores dentro do range
    (cada curva soma 100%). Retorna (hists, bordas), com hists[fold][comparacao] = % por bin.
    """
    if x_max is None:
        maximo = max(float(_carregar_wass_pairs(pasta_wass, fold_ref, nome).max()) for nome in COMPARACOES_WASS)
        x_max = (1 + folga) * maximo
    bordas = np.linspace(0.0, x_max, bins + 1)

    hists = {}
    for fold in folds:
        hists[fold] = {}
        for nome in COMPARACOES_WASS:
            dados = _carregar_wass_pairs(pasta_wass, fold, nome)
            contagens, _ = np.histogram(dados, bins=bordas)  # bins uniformes: processa em blocos
            fora = dados.size - int(contagens.sum())
            if fora:
                print(f"  Fold {fold:02d} {nome}: {fora:,} de {dados.size:,} valores fora do range")
            hists[fold][nome] = 100 * contagens / contagens.sum()
        print(f"Fold {fold:02d} concluído", flush=True)
    return hists, bordas

def _painel_wass_pairs(ax, bordas, preenchido, cor, label, contorno, titulo, y_log):
    ax.stairs(preenchido, bordas, fill=True, alpha=0.7, color=cor, label=label)
    ax.stairs(contorno, bordas, linewidth=2, color=COR_REAL, label="Real × Synthetic")
    ax.set_title(titulo, fontsize='large')  # painéis estreitos: 10 colunas
    if y_log:
        ax.set_yscale("log")

def plotar_wass_pairs_kfold(hists: dict, bordas: np.ndarray, fold_ref: int = 0,
                            n_linhas: int = 2, n_colunas: int = 10,
                            save: bool = False, save_name: str = 'wass_pairs_kfold', target: int = 1,
                            y_log: bool = False):
    """
    Grid com dois painéis por fold: Real×Real vs Real×Sint e Sint×Sint vs Real×Sint.
    Todos os painéis têm os mesmos limites: x = range dos bins; y = de 0 a 1,05 × a maior
    porcentagem do fold_ref (linear) ou, com y_log, da menor não nula ÷ 2 à maior × 2.
    A escala linear esconde o ruído da cauda (poucos pares por bin); y_log=True a evidencia.
    """
    cores = target_color(target)
    folds = list(hists)
    assert 2 * len(folds) <= n_linhas * n_colunas, "Grid pequeno para dois painéis por fold"

    ref = np.concatenate([hists[fold_ref][nome] for nome in COMPARACOES_WASS])
    ylim = (ref[ref > 0].min() / 2, ref.max() * 2) if y_log else (0, ref.max() * 1.05)

    fig, axes = plt.subplots(n_linhas, n_colunas, figsize=FIGSIZE_GRID_PARES, layout="constrained")
    axes = axes.ravel()
    for i, fold in enumerate(folds):
        h = hists[fold]
        _painel_wass_pairs(axes[2 * i], bordas, h["real_vs_real"], cores['preenchimento'], "Real × Real",
                           h["real_vs_synthetic"], f"Fold {fold:02d}: Real×Real vs Real×Sint", y_log)
        _painel_wass_pairs(axes[2 * i + 1], bordas, h["synthetic_vs_synthetic"], "green", "Synthetic × Synthetic",
                           h["real_vs_synthetic"], f"Fold {fold:02d}: Sint×Sint vs Real×Sint", y_log)
    for ax in axes[:2 * len(folds)]:
        ax.set_xlim(bordas[0], bordas[-1])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Wasserstein Distance")
        ax.set_ylabel("Distances per bin (%, log scale)" if y_log else "Distance per bin (%)")
    for ax in axes[2 * len(folds):]:
        ax.set_visible(False)
    axes[0].legend()
    axes[1].legend()

    fig.suptitle(f"Wasserstein Distances between Events — {len(folds)} folds")
    _finalizar(fig, save, save_name)
