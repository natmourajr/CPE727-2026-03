"""Investigação fold a fold: validação × sintético do mesmo fold, em histogramas e QQ-plots."""
import matplotlib.pyplot as plt

from ..plot_config import FIGSIZE_GRID_FOLDS
from ..stats import calcular_energia, calcular_r_eta
from ..visualisation.base import HIST_BINS, _figura_hist, _finalizar, _painel_hist
from ..visualisation.distribuicoes import E_HFAC, E_HFAC_ALT, N_QUANTIS_QQ, _figura_qq


def _opcoes_fold(bins, target: int, opcoes_hist: dict) -> dict:
    """Opções comuns dos painéis por fold: bins=None usa HIST_BINS e a legenda traz o p-valor do chi2."""
    return dict(bins=HIST_BINS if bins is None else bins, chi2_p=True, loc='upper right', target=target, **opcoes_hist)


# =============================================================================
# Um Painel por Fold
# =============================================================================
def _grid_folds_regiao(reais: list, fakes: list, funcao_regiao, regiao: str, xlabel: str,
                       titulo: str, bins: int, save: bool, save_name: str, target: int, opcoes_hist: dict):
    """Grid 2x5 com um painel por fold da variável `regiao`. funcao_regiao: matriz -> {região: array 1D}."""
    fig = plt.figure(figsize=FIGSIZE_GRID_FOLDS)
    externo = fig.add_gridspec(2, 5, hspace=0.2, wspace=0.25, top=0.93)

    for indice, (real_fold, fake_fold, celula) in enumerate(zip(reais, fakes, externo)):
        _painel_hist(fig, celula, funcao_regiao(real_fold)[regiao], funcao_regiao(fake_fold)[regiao], xlabel,
                     titulo=f'Fold {indice:02d}', **_opcoes_fold(bins, target, opcoes_hist))

    fig.suptitle(titulo)
    _finalizar(fig, save, save_name)

def plotar_energia_regiao_kfolds(reais: list, fakes: list, regiao: str, bins: int = None, save: bool = False,
                                 save_name: str = None, target: int = 1, **opcoes_hist):
    """
    Um painel por fold com a energia depositada na região `regiao`.
    opcoes_hist: binning, rebin, comparacao e flow (ver visualisation.base._desenhar_hist).
    """
    _grid_folds_regiao(reais, fakes, calcular_energia, regiao, 'Energy',
                       f'Energy Distribution in Region {regiao} Across Folds',
                       bins, save, save_name or f'energia_{regiao}_kfolds', target, opcoes_hist)

def plotar_r_eta_regiao_kfolds(reais: list, fakes: list, regiao: str, bins: int = None, save: bool = False,
                               save_name: str = None, target: int = 1, **opcoes_hist):
    """
    Um painel por fold com o R_eta da região `regiao`.
    opcoes_hist: binning, rebin, comparacao e flow (ver visualisation.base._desenhar_hist).
    """
    _grid_folds_regiao(reais, fakes, calcular_r_eta, regiao, r'$E_R$',
                       f'$E_R$ Distribution in Region {regiao} Across Folds',
                       bins, save, save_name or f'r_eta_{regiao}_kfolds', target, opcoes_hist)


# =============================================================================
# Um Fold
# =============================================================================
def plotar_energia_fold_regiao(reais: list, fakes: list, fold: int, regiao: str, bins: int = None, save: bool = False,
                               save_name: str = None, target: int = 1, **opcoes_hist):
    """Energia depositada na região `regiao` do fold `fold`. opcoes_hist: ver visualisation.base._desenhar_hist."""
    _figura_hist(calcular_energia(reais[fold])[regiao], calcular_energia(fakes[fold])[regiao], 'Energy',
                 f'Deposited Energy - Region {regiao} - Fold {fold:02d}',
                 save, save_name or f'energia_{regiao}_fold_{fold:02d}', **_opcoes_fold(bins, target, opcoes_hist))

def plotar_r_eta_fold_regiao(reais: list, fakes: list, fold: int, regiao: str, bins: int = None, save: bool = False,
                             save_name: str = None, target: int = 1, **opcoes_hist):
    """R_eta da região `regiao` do fold `fold`. opcoes_hist: ver visualisation.base._desenhar_hist."""
    _figura_hist(calcular_r_eta(reais[fold])[regiao], calcular_r_eta(fakes[fold])[regiao], r'$E_R$',
                 f'$E_R$ - Region {regiao} - Fold {fold:02d}',
                 save, save_name or f'r_eta_{regiao}_fold_{fold:02d}', **_opcoes_fold(bins, target, opcoes_hist))

def plotar_e_hfac_fold(reais: list, fakes: list, fold: int, bins: int = None, save: bool = False,
                       save_name: str = None, target: int = 1, **opcoes_hist):
    """E_EM / E_Total do fold `fold`. opcoes_hist: ver visualisation.base._desenhar_hist."""
    funcao, titulo, xlabel = E_HFAC
    _figura_hist(funcao(reais[fold]), funcao(fakes[fold]), xlabel, f'{titulo} - Fold {fold:02d}',
                 save, save_name or f'e_hfac_fold_{fold:02d}', **_opcoes_fold(bins, target, opcoes_hist))

def plotar_e_hfac_alt_fold(reais: list, fakes: list, fold: int, bins: int = None, save: bool = False,
                           save_name: str = None, target: int = 1, **opcoes_hist):
    """E_EM / E_HAD do fold `fold`. opcoes_hist: ver visualisation.base._desenhar_hist."""
    funcao, titulo, xlabel = E_HFAC_ALT
    _figura_hist(funcao(reais[fold]), funcao(fakes[fold]), xlabel, f'{titulo} - Fold {fold:02d}',
                 save, save_name or f'e_hfac_alt_fold_{fold:02d}', **_opcoes_fold(bins, target, opcoes_hist))


# =============================================================================
# QQ-plots
# =============================================================================
def plotar_qq_energia_fold_regiao(reais: list, fakes: list, fold: int, regiao: str,
                                  n_quantis: int = N_QUANTIS_QQ, save: bool = False, save_name: str = None,
                                  target: int = 1):
    """QQ-plot da energia depositada na região `regiao` do fold `fold`."""
    _figura_qq(calcular_energia(reais[fold])[regiao], calcular_energia(fakes[fold])[regiao],
                       n_quantis, f'Q-Q Plot Deposited Energy - Region {regiao} - Fold {fold:02d}', 'Energy',
                       save, save_name or f'qq_energia_{regiao}_fold_{fold:02d}', target)

def plotar_qq_r_eta_fold_regiao(reais: list, fakes: list, fold: int, regiao: str,
                                n_quantis: int = N_QUANTIS_QQ, save: bool = False, save_name: str = None,
                                target: int = 1):
    """QQ-plot do R_eta da região `regiao` do fold `fold`."""
    _figura_qq(calcular_r_eta(reais[fold])[regiao], calcular_r_eta(fakes[fold])[regiao],
                       n_quantis, f'Q-Q Plot $E_R$ - Region {regiao} - Fold {fold:02d}', r'$E_R$',
                       save, save_name or f'qq_r_eta_{regiao}_fold_{fold:02d}', target)
