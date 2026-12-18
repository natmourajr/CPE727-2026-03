"""Distribuições: um anel, perfil dos anéis, energia e R_eta por região, frações de energia."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from ..plot_config import REGIOES_CALORIMETRO, COR_REAL, FIGSIZE_PADRAO, FIGSIZE_GRID_REGIOES, FIGSIZE_QQ, target_color
from ..stats import calcular_energia, calcular_r_eta, calcular_e_hfac, calcular_e_hfac_alt
from .base import _decorar_eixo_aneis, _figura_hist, _finalizar, _nome_regiao, _painel_chave, _painel_hist, _titulo_barras

# Variáveis por evento: (função matriz -> array 1D, título, rótulo do eixo X)
E_HFAC = (calcular_e_hfac, 'Electromagnetic Energy / Total Energy', r'$E_{EM} / E_{Total}$')
E_HFAC_ALT = (calcular_e_hfac_alt, 'Electromagnetic Energy / Hadronic Energy', r'$E_{EM} / E_{HAD}$')

# Variáveis por região: (função matriz -> {região: array 1D}, título, rótulo do eixo X)
ENERGIA = (calcular_energia, 'Deposited Energy', 'Energy')
R_ETA = (calcular_r_eta, '$E_R$', r'$E_R$')

N_QUANTIS_QQ = 1000  # pontos da curva do QQ-plot (grade uniforme de 0 a 1)


# =============================================================================
# Um Anel
# =============================================================================
def plotar_anel(matrix_real: np.ndarray, matrix_fake: np.ndarray, indice_anel: int, save: bool = False,
                save_name: str = None, target: int = 1, **opcoes_hist):
    """
    Distribuição de energia de um anel, com a região do calorímetro no título.
    opcoes_hist: bins, binning, rebin, comparacao e flow (ver base._desenhar_hist).
    """
    titulo = f'Energy Distribution - Ring {indice_anel} ({_nome_regiao(indice_anel)})'
    _figura_hist(matrix_real[:, indice_anel], matrix_fake[:, indice_anel], 'Deposited Energy', titulo,
                 save, save_name or titulo.replace(' ', '_'), metricas=False, target=target, **opcoes_hist)

def plotar_kde_anel(matrix_real: np.ndarray, matrix_fake: np.ndarray, indice_anel: int, save: bool = False,
                    save_name: str = None, target: int = 1):
    """Histograma do real com as KDEs do real e do sintético, para um anel."""
    dados_real = matrix_real[:, indice_anel]
    dados_fake = matrix_fake[:, indice_anel]
    vmin = min(dados_real.min(), dados_fake.min())
    vmax = max(dados_real.max(), dados_fake.max())

    limite_amostras = 50000
    if len(dados_real) > limite_amostras:
        amostra_real = np.random.choice(dados_real, limite_amostras, replace=False)
        amostra_fake = np.random.choice(dados_fake, limite_amostras, replace=False)
    else:
        amostra_real, amostra_fake = dados_real, dados_fake

    x_grid = np.linspace(vmin, vmax, 1000)
    titulo = f'Energy Density (Hybrid) - Ring {indice_anel} ({_nome_regiao(indice_anel)})'

    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    ax.hist(dados_real, bins=200, range=(vmin, vmax), density=True, alpha=0.3, color='gray',
            label='Real (Raw Histogram)')
    ax.plot(x_grid, gaussian_kde(amostra_real).evaluate(x_grid), color='black', linewidth=2.5, label='Real (KDE)')
    ax.plot(x_grid, gaussian_kde(amostra_fake).evaluate(x_grid), color=target_color(target)['preenchimento'],
            linewidth=2.5, linestyle='--', label='Synthetic (KDE)')
    ax.set_title(titulo)
    ax.set_xlabel('Normalized Energy')
    ax.set_ylabel('Probability Density')
    ax.set_xlim(vmin, vmax)
    ax.legend()
    fig.tight_layout()
    _finalizar(fig, save, save_name or titulo.replace(' ', '_'))


# =============================================================================
# Perfil dos Anéis
# =============================================================================
def comparar_perfil_aneis(real_matrix: np.ndarray, fake_matrix: np.ndarray, save: bool = False,
                          save_name: str = 'comparar_perfil_aneis', target: int = 1):
    """Perfil longitudinal de deposição de energia (média ± 3 desvios padrão)."""
    mean_real, std_real = np.mean(real_matrix, axis=0), np.std(real_matrix, axis=0)
    mean_fake, std_fake = np.mean(fake_matrix, axis=0), np.std(fake_matrix, axis=0)
    x = np.arange(1, real_matrix.shape[1] + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    ax.plot(x, mean_fake, linewidth=2, color=COR_REAL, label='Synthetic (Mean)')
    ax.plot(x, mean_fake + 3 * std_fake, linewidth=2, linestyle=':', color=COR_REAL, label='Synthetic (±3 SD)')
    ax.plot(x, mean_fake - 3 * std_fake, linewidth=2, linestyle=':', color=COR_REAL)
    ax.plot(x, mean_real, linewidth=2, color='royalblue', linestyle='--', label='Real (Mean)')
    ax.fill_between(x, mean_real - 3 * std_real, mean_real + 3 * std_real, alpha=0.5,
                    color=target_color(target)['preenchimento'], label='Real (±3 SD)')

    _decorar_eixo_aneis(ax, x, nomes_regioes=True)
    ax.set_xlabel('Calorimeter Ring Index')
    ax.set_ylabel('Normalized Deposited Energy')
    _titulo_barras(ax, 'Longitudinal Profile: Energy Deposition (Real vs Synthetic)')
    ax.legend(loc='center right')
    fig.tight_layout()
    _finalizar(fig, save, save_name)


# =============================================================================
# Energia e R_eta por Região, Frações de Energia
# =============================================================================
def _grid_regioes(matrix_real, matrix_fake, por_regiao: tuple, por_evento: tuple, save: bool, save_name: str,
                  target: int, opcoes_hist: dict):
    """
    Grid 2x4 com um painel por região. por_regiao: ver ENERGIA e R_ETA.
    O 8º painel tem a variável por_evento (ver E_HFAC) ou, se ela for None, a chave de leitura.
    """
    funcao_regiao, _, xlabel = por_regiao
    dict_real, dict_fake = funcao_regiao(matrix_real), funcao_regiao(matrix_fake)
    fig = plt.figure(figsize=FIGSIZE_GRID_REGIOES)
    externo = fig.add_gridspec(2, 4, hspace=0.2, wspace=0.25)

    for celula, (regiao, _, _) in zip(externo, REGIOES_CALORIMETRO):
        _painel_hist(fig, celula, dict_real[regiao], dict_fake[regiao], f'{xlabel} {regiao}', titulo_legenda=regiao,
                     amostras_na_legenda=por_evento is not None, target=target, **opcoes_hist)

    if por_evento is None:
        _painel_chave(fig.add_subplot(externo[7]), target)
    else:
        funcao, titulo_evento, xlabel_evento = por_evento
        _painel_hist(fig, externo[7], funcao(matrix_real), funcao(matrix_fake), xlabel_evento,
                     titulo_legenda=titulo_evento, target=target, **opcoes_hist)
    _finalizar(fig, save, save_name)

def _figura_por_evento(matrix_real, matrix_fake, por_evento: tuple, save: bool, save_name: str, target: int,
                       opcoes_hist: dict):
    funcao, titulo, xlabel = por_evento
    _figura_hist(funcao(matrix_real), funcao(matrix_fake), xlabel, titulo, save, save_name, target=target, **opcoes_hist)

def plotar_energia(matrix_real: np.ndarray, matrix_fake: np.ndarray, save: bool = False, save_name: str = 'energia',
                   target: int = 1, **opcoes_hist):
    """
    Energia depositada por região do calorímetro.
    opcoes_hist: bins, binning, rebin, comparacao e flow (ver base._desenhar_hist).
    """
    _grid_regioes(matrix_real, matrix_fake, ENERGIA, None, save, save_name, target, opcoes_hist)

def plotar_r_eta(matrix_real: np.ndarray, matrix_fake: np.ndarray, save: bool = False, save_name: str = 'r_eta',
                 target: int = 1, **opcoes_hist):
    """
    R_eta por região do calorímetro.
    opcoes_hist: bins, binning, rebin, comparacao e flow (ver base._desenhar_hist).
    """
    _grid_regioes(matrix_real, matrix_fake, R_ETA, None, save, save_name, target, opcoes_hist)

def plotar_energia_com_hfac_alt(matrix_real: np.ndarray, matrix_fake: np.ndarray, save: bool = False,
                                save_name: str = 'energia_com_hfac_alt', target: int = 1, **opcoes_hist):
    """Energia por região e E_EM / E_HAD no 8º painel. opcoes_hist: ver base._desenhar_hist."""
    _grid_regioes(matrix_real, matrix_fake, ENERGIA, E_HFAC_ALT, save, save_name, target, opcoes_hist)

def plotar_r_eta_com_hfac(matrix_real: np.ndarray, matrix_fake: np.ndarray, save: bool = False,
                          save_name: str = 'r_eta_com_hfac', target: int = 1, **opcoes_hist):
    """R_eta por região e E_EM / E_Total no 8º painel. opcoes_hist: ver base._desenhar_hist."""
    _grid_regioes(matrix_real, matrix_fake, R_ETA, E_HFAC, save, save_name, target, opcoes_hist)

def plotar_e_hfac(matrix_real: np.ndarray, matrix_fake: np.ndarray, save: bool = False, save_name: str = 'e_hfac',
                  target: int = 1, **opcoes_hist):
    """Fração de energia eletromagnética pela energia total. opcoes_hist: ver base._desenhar_hist."""
    _figura_por_evento(matrix_real, matrix_fake, E_HFAC, save, save_name, target, opcoes_hist)

def plotar_e_hfac_alt(matrix_real: np.ndarray, matrix_fake: np.ndarray, save: bool = False,
                      save_name: str = 'e_hfac_alt', target: int = 1, **opcoes_hist):
    """Razão entre a energia eletromagnética e a hadrônica. opcoes_hist: ver base._desenhar_hist."""
    _figura_por_evento(matrix_real, matrix_fake, E_HFAC_ALT, save, save_name, target, opcoes_hist)


# =============================================================================
# QQ-plots
# =============================================================================
def _figura_qq(dados_real, dados_fake, n_quantis: int, titulo: str, label: str,
               save: bool, save_name: str, target: int = 1):
    """QQ-plot real × sintético: curva com n_quantis quantis de 0 a 1, real em x, sintético em y."""
    quantis = np.linspace(0, 1, n_quantis)
    eixo_x = np.quantile(dados_real, quantis)
    eixo_y = np.quantile(dados_fake, quantis)

    fig, ax = plt.subplots(figsize=FIGSIZE_QQ)
    ax.plot(eixo_x, eixo_y, color=target_color(target)['preenchimento'], linewidth=2.5, label='Quantiles')

    limite_inferior = min(eixo_x.min(), eixo_y.min())
    limite_superior = max(eixo_x.max(), eixo_y.max())
    ax.plot([limite_inferior, limite_superior], [limite_inferior, limite_superior],
            color=COR_REAL, linestyle='--', label='$y = x$')

    ax.set_title(titulo)
    ax.set_xlabel(f'{label} (Real)')
    ax.set_ylabel(f'{label} (Synthetic)')
    ax.legend(loc='upper left')
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_qq_energia(matrix_real: np.ndarray, matrix_fake: np.ndarray, regiao: str, n_quantis: int = N_QUANTIS_QQ,
                      save: bool = False, save_name: str = None, target: int = 1):
    """QQ-plot da energia depositada na região `regiao`."""
    _figura_qq(calcular_energia(matrix_real)[regiao], calcular_energia(matrix_fake)[regiao], n_quantis,
               f'Q-Q Plot Deposited Energy - Region {regiao}', 'Energy',
               save, save_name or f'qq_energia_{regiao}', target)

def plotar_qq_r_eta(matrix_real: np.ndarray, matrix_fake: np.ndarray, regiao: str, n_quantis: int = N_QUANTIS_QQ,
                    save: bool = False, save_name: str = None, target: int = 1):
    """QQ-plot do R_eta da região `regiao`."""
    _figura_qq(calcular_r_eta(matrix_real)[regiao], calcular_r_eta(matrix_fake)[regiao], n_quantis,
               f'Q-Q Plot $E_R$ - Region {regiao}', r'$E_R$',
               save, save_name or f'qq_r_eta_{regiao}', target)
