"""Histogramas com todos os folds sobrepostos: anel, energia, R_eta e frações de energia."""
import numpy as np
import matplotlib.pyplot as plt

from ..plot_config import (ALPHA_STEP_KFOLD, COR_REAL, FIGSIZE_GRID_REGIOES, FIGSIZE_PADRAO, REGIOES_CALORIMETRO,
                           target_color)
from ..stats import calcular_metricas_aderencia
from ..visualisation.base import _finalizar, _limites_hist, _nome_regiao
from ..visualisation.distribuicoes import E_HFAC, E_HFAC_ALT, ENERGIA, R_ETA

CRITERIOS_ADERENCIA = [
    ('chi2_pvalue', r'$\chi^2$ p > 0.05', lambda v: v > 0.05),
    ('ks_pvalue',   'KS p > 0.05',         lambda v: v > 0.05),
    ('ad_pvalue',   'AD p > 0.05',         lambda v: v > 0.05),
]


def _hist_kfold(ax, reais: list, fakes: list, alpha_real: float, bins: int = None, target: int = 1):
    """
    Histogramas de densidade com bordas comuns: range de _limites_hist na validação do
    fold 0 e `bins` bins (None: sqrt(n_val do fold 0)). Cada fold real é preenchido na
    mesma cor com alpha pequeno; cada fold sintético é um step com alpha menor ainda. A
    sobreposição mostra a faixa entre folds nos dois casos.
    reais/fakes: listas de arrays 1D, um por fold.
    """
    cores = target_color(target)
    n_bins = bins if bins is not None else int(np.sqrt(len(reais[0])))
    bordas = np.linspace(*_limites_hist(reais[0]), n_bins + 1)

    for real in reais:
        dens, _ = np.histogram(real, bins=bordas, density=True)
        ax.stairs(dens, bordas, fill=True, color=cores['preenchimento'], alpha=alpha_real)
    ax.fill([], [], color=cores['preenchimento'], label=f'Real val ({len(reais)} folds)')  # legenda opaca

    for fake in fakes:
        dens, _ = np.histogram(fake, bins=bordas, density=True)
        ax.stairs(dens, bordas, color=COR_REAL, linewidth=1.5, alpha=ALPHA_STEP_KFOLD)
    ax.plot([], [], color=COR_REAL, linewidth=1.5, label=f'Synthetic ({len(fakes)} folds)')  # legenda opaca

    # % de folds aprovados em cada teste (val × sintético do mesmo fold);
    # bolinha verde se passou em mais de 50% dos folds, vermelha caso contrário
    metricas = [calcular_metricas_aderencia(r, f) for r, f in zip(reais, fakes)]
    for chave, rotulo, passou in CRITERIOS_ADERENCIA:
        n_ok = sum(passou(m[chave]) for m in metricas)
        cor = 'green' if n_ok > len(metricas) / 2 else 'red'
        ax.plot([], [], 'o', color=cor, markersize=8,
                label=f'{rotulo}: {n_ok}/{len(metricas)} ({100 * n_ok / len(metricas):.0f}%)')

    ax.set_ylabel('Density')

def _painel_unico_kfold(painel: tuple, alpha_real: float, bins: int, save: bool, save_name: str, target: int = 1):
    """Um histograma k-fold numa figura. painel: (titulo, xlabel, reais, fakes)."""
    titulo, xlabel, reais, fakes = painel
    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    _hist_kfold(ax, reais, fakes, alpha_real, bins, target)
    ax.set_title(f'{titulo} — {len(reais)} folds')
    ax.set_xlabel(xlabel)
    ax.legend(loc='upper left')
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def _grid_kfold(paineis: list, titulo: str, alpha_real: float, bins: int, save: bool, save_name: str,
                target: int = 1):
    """
    Grid 2x4 de histogramas k-fold. paineis: lista de (titulo, xlabel, reais, fakes),
    com reais/fakes listas de arrays 1D por fold. Eixos sobrando são removidos.
    """
    fig, axes = plt.subplots(2, 4, figsize=FIGSIZE_GRID_REGIOES)
    axes = axes.flatten()
    for ax, (titulo_painel, xlabel, reais, fakes) in zip(axes, paineis):
        _hist_kfold(ax, reais, fakes, alpha_real, bins, target)
        ax.set_title(titulo_painel)
        ax.set_xlabel(xlabel)
        ax.legend(loc='upper left')
    for ax in axes[len(paineis):]:
        fig.delaxes(ax)

    fig.suptitle(f'{titulo} — {len(paineis[0][2])} folds')
    fig.tight_layout(rect=(0, 0, 1, 0.97))  # reserva o topo para o suptitle
    _finalizar(fig, save, save_name)

def _paineis_por_regiao(reais: list, fakes: list, por_regiao: tuple) -> list:
    """Um painel por região. por_regiao: ver ENERGIA e R_ETA em visualisation/distribuicoes.py."""
    funcao_regiao, titulo, xlabel = por_regiao
    dict_reais = [funcao_regiao(r) for r in reais]
    dict_fakes = [funcao_regiao(f) for f in fakes]
    return [(f'{titulo} - Region {regiao}', xlabel, [d[regiao] for d in dict_reais], [d[regiao] for d in dict_fakes])
            for regiao, _, _ in REGIOES_CALORIMETRO]

def _painel_global(reais: list, fakes: list, por_evento: tuple) -> tuple:
    """Painel de uma variável por evento. por_evento: ver E_HFAC e E_HFAC_ALT em visualisation/distribuicoes.py."""
    funcao, titulo, xlabel = por_evento
    return (titulo, xlabel, [funcao(r) for r in reais], [funcao(f) for f in fakes])


def plotar_anel_kfold(reais: list, fakes: list, indice_anel: int, alpha_real: float = 0.1, bins: int = None,
                      save: bool = False, save_name: str = None, target: int = 1):
    """Distribuição de energia de um anel: validação de cada fold sobreposta × sintético de cada fold."""
    painel = (f'Energy Distribution - Ring {indice_anel} ({_nome_regiao(indice_anel)})', 'Deposited Energy',
              [r[:, indice_anel] for r in reais], [f[:, indice_anel] for f in fakes])
    _painel_unico_kfold(painel, alpha_real, bins, save, save_name or f'anel_{indice_anel}_kfold', target)

def plotar_energia_kfold(reais: list, fakes: list, alpha_real: float = 0.1, bins: int = None,
                         save: bool = False, save_name: str = 'energia_kfold', target: int = 1):
    """Energia depositada por região do calorímetro."""
    _grid_kfold(_paineis_por_regiao(reais, fakes, ENERGIA), 'Deposited Energy by Region',
                alpha_real, bins, save, save_name, target)

def plotar_r_eta_kfold(reais: list, fakes: list, alpha_real: float = 0.1, bins: int = None,
                       save: bool = False, save_name: str = 'r_eta_kfold', target: int = 1):
    """R_eta por região do calorímetro."""
    _grid_kfold(_paineis_por_regiao(reais, fakes, R_ETA), '$E_R$ by Region',
                alpha_real, bins, save, save_name, target)

def plotar_e_hfac_kfold(reais: list, fakes: list, alpha_real: float = 0.1, bins: int = None,
                        save: bool = False, save_name: str = 'e_hfac_kfold', target: int = 1):
    """E_EM / E_Total."""
    _painel_unico_kfold(_painel_global(reais, fakes, E_HFAC), alpha_real, bins, save, save_name, target)

def plotar_e_hfac_alt_kfold(reais: list, fakes: list, alpha_real: float = 0.1, bins: int = None,
                            save: bool = False, save_name: str = 'e_hfac_alt_kfold', target: int = 1):
    """E_EM / E_HAD."""
    _painel_unico_kfold(_painel_global(reais, fakes, E_HFAC_ALT), alpha_real, bins, save, save_name, target)

def plotar_energia_com_hfac_alt_kfold(reais: list, fakes: list, alpha_real: float = 0.1, bins: int = None,
                                      save: bool = False, save_name: str = 'energia_com_hfac_alt_kfold', target: int = 1):
    """Energia por região e E_EM / E_HAD no 8º painel."""
    paineis = _paineis_por_regiao(reais, fakes, ENERGIA) + [_painel_global(reais, fakes, E_HFAC_ALT)]
    _grid_kfold(paineis, 'Deposited Energy by Region', alpha_real, bins, save, save_name, target)

def plotar_r_eta_com_hfac_kfold(reais: list, fakes: list, alpha_real: float = 0.1, bins: int = None,
                                save: bool = False, save_name: str = 'r_eta_com_hfac_kfold', target: int = 1):
    """R_eta por região e E_EM / E_Total no 8º painel."""
    paineis = _paineis_por_regiao(reais, fakes, R_ETA) + [_painel_global(reais, fakes, E_HFAC)]
    _grid_kfold(paineis, '$E_R$ by Region', alpha_real, bins, save, save_name, target)
