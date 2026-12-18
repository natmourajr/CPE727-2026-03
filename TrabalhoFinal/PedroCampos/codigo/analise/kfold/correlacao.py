"""Matrizes de correlação por fold: uma linha por fold, com Real, Real - Synthetic e Synthetic."""
import matplotlib.pyplot as plt

from ..plot_config import FIGSIZE_CORRELACAO
from ..stats import calcular_correlacao, calcular_correlacao_camadas
from ..visualisation.base import _finalizar
from ..visualisation.correlacao import _linha_correlacao_aneis, _linha_correlacao_camadas


def _grid_correlacao_kfold(reais: list, fakes: list, funcao_corr, desenhar_linha, corr: str,
                           save: bool, save_name: str):
    largura, altura = FIGSIZE_CORRELACAO
    fig, axes = plt.subplots(len(reais), 3, figsize=(largura, altura * len(reais)), squeeze=False)
    for fold, (real, fake, linha) in enumerate(zip(reais, fakes, axes)):
        desenhar_linha(linha, funcao_corr(real, corr), funcao_corr(fake, corr), prefixo=f"Fold {fold:02d}: ")
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_correlacao_kfold(reais: list, fakes: list, corr: str = "spearman",
                            save: bool = False, save_name: str = 'correlacao_kfold'):
    """Correlação entre os 100 anéis de cada fold."""
    _grid_correlacao_kfold(reais, fakes, calcular_correlacao, _linha_correlacao_aneis, corr, save, save_name)

def plotar_correlacao_camadas_kfold(reais: list, fakes: list, corr: str = "spearman",
                                    save: bool = False, save_name: str = 'correlacao_camadas_kfold'):
    """Correlação entre as energias das camadas de cada fold."""
    _grid_correlacao_kfold(reais, fakes, calcular_correlacao_camadas, _linha_correlacao_camadas, corr, save, save_name)
