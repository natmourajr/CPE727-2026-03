"""Gráficos por anel com todos os folds: média ± desvio padrão entre folds."""
import numpy as np

from ..plot_config import ALPHA_STEP_KFOLD, COR_REAL, target_color
from ..stats import calcular_js, calcular_wd, calcular_chi2, calcular_ks_p, calcular_ad_p
from ..visualisation.base import ESCALA_JS, _finalizar, _frame_barras, _frame_barras_com_diferenca, _titulo_barras
from .dados import _comparado_por_fold, metrica_por_fold


def _media_desvio(valores: np.ndarray):
    return valores.mean(axis=0), valores.std(axis=0, ddof=1)

def _barras_media(ax, x, media, desvio, cor=None, cor_linha=None, label=None, target: int = 1):
    """cor/cor_linha None: preenchimento/linha da paleta do target."""
    cores = target_color(target)
    ax.bar(x, media, color=cor or cores['preenchimento'], edgecolor=cor_linha or cores['linha'], alpha=0.8, label=label)
    ax.errorbar(x, media, yerr=desvio, fmt='none', ecolor='black', elinewidth=1, capsize=2, alpha=0.5)


# =============================================================================
# Distância de Jensen-Shannon
# =============================================================================
def plotar_js_kfold(reais: list, fakes: list, y_lim: int = 100, save: bool = False, save_name: str = 'js_kfold',
                    target: int = 1):
    """Distância de Jensen-Shannon por anel, em % de sqrt(ln 2)."""
    media, desvio = _media_desvio(metrica_por_fold(reais, fakes, calcular_js) * ESCALA_JS)

    fig, ax, x = _frame_barras()
    _barras_media(ax, x, media, desvio, label='Jensen-Shannon Error (%)', target=target)
    ax.set_ylim(0, y_lim)
    ax.set_ylabel('Jensen-Shannon Discrepancy (%)')
    _titulo_barras(ax, f'Jensen-Shannon Distance by Ring (%) — {len(reais)} folds')
    fig.tight_layout()
    _finalizar(fig, save, save_name)


# =============================================================================
# Distância de cada Fold ao Treino, com o Painel da Diferença
# =============================================================================
def _plotar_comparado_kfold(ref: np.ndarray, sint: np.ndarray, titulo: str, ylabel: str,
                            y_lim, alpha_ref: float, save: bool, save_name: str, target: int = 1):
    """
    Distância de cada fold ao seu conjunto de treino, por anel.
    Preenchido: real treino × real val de cada fold sobreposto com alpha baixo (degradê min → max).
    Steps: real treino × sintético val de cada fold, sobrepostos com alpha ALPHA_STEP_KFOLD.
    O painel inferior mostra a diferença média ± desvio entre folds.
    """
    cores = target_color(target)
    fig, ax, ax_dif, x = _frame_barras_com_diferenca()
    bordas = np.arange(0.5, len(x) + 1)
    for ref_fold in ref:
        ax.stairs(ref_fold, bordas, fill=True, color=cores['preenchimento'], alpha=alpha_ref)
    ax.fill([], [], color=cores['preenchimento'], label=f'Validation distance ({ref.shape[0]} folds)')  # legenda opaca
    for sint_fold in sint:
        ax.stairs(sint_fold, bordas, color=COR_REAL, linewidth=1.5, alpha=ALPHA_STEP_KFOLD)
    ax.plot([], [], color=COR_REAL, linewidth=1.5, label=f'Synthetic distance ({sint.shape[0]} folds)')  # legenda opaca

    if y_lim is not None:
        ax.set_ylim(0, y_lim)
    ax.set_ylabel(ylabel)
    _titulo_barras(ax, f'{titulo} — {ref.shape[0]} folds')
    ax.legend(loc='upper right')

    # Painel inferior: diferença (sintético − validação) por fold, média ± desvio entre folds
    media_dif, desvio_dif = _media_desvio(sint - ref)
    ax_dif.axhline(0, color=cores['referencia'], linestyle='--', alpha=0.7)
    ax_dif.errorbar(x, media_dif, yerr=desvio_dif, fmt='s', color=COR_REAL, markersize=4,
                    ecolor=COR_REAL, elinewidth=1, capsize=2)
    ax_dif.set_ylabel('Synthetic − Validation')

    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_js_comparado_kfold(rings: np.ndarray, particoes: list, sints: list, y_lim: int = 100,
                              alpha_ref: float = 0.1, save: bool = False, save_name: str = 'js_comparado_kfold',
                              target: int = 1):
    """Jensen-Shannon por anel (% de sqrt(ln 2)) de val e sintético de cada fold ao treino."""
    ref, sint = _comparado_por_fold(rings, particoes, sints, calcular_js)
    _plotar_comparado_kfold(ref * ESCALA_JS, sint * ESCALA_JS,
                            'Jensen-Shannon Distance of the Folds to the Training Set (%)',
                            'Jensen-Shannon Discrepancy (%)', y_lim, alpha_ref, save, save_name, target)

def plotar_wd_comparado_kfold(rings: np.ndarray, particoes: list, sints: list,
                              alpha_ref: float = 0.1, save: bool = False, save_name: str = 'wd_comparado_kfold',
                              target: int = 1):
    """Wasserstein por anel de val e sintético de cada fold ao treino."""
    ref, sint = _comparado_por_fold(rings, particoes, sints, calcular_wd)
    _plotar_comparado_kfold(ref, sint, 'Wasserstein Distance of the Folds to the Training Set',
                            'Wasserstein Distance', None, alpha_ref, save, save_name, target)


# =============================================================================
# Testes de Aderência
# =============================================================================
def _plotar_p_kfold(p_por_fold: np.ndarray, titulo: str, alpha: float, save: bool, save_name: str, target: int = 1):
    """
    Barras com a média do p-valor por anel. O anel é aprovado se a média >= alpha.
    A legenda mostra a média ± desvio, entre folds, da % de anéis aprovados em cada fold.
    """
    cores = target_color(target)
    media, desvio = _media_desvio(p_por_fold)
    aprovados = media >= alpha
    pct_por_fold = 100.0 * np.mean(p_por_fold >= alpha, axis=1)

    fig, ax, x = _frame_barras()
    if np.any(aprovados):
        _barras_media(ax, x[aprovados], media[aprovados], desvio[aprovados],
                      label=f'Passed: {pct_por_fold.mean():.1f} ± {pct_por_fold.std(ddof=1):.1f}%', target=target)
    if np.any(~aprovados):
        _barras_media(ax, x[~aprovados], media[~aprovados], desvio[~aprovados],
                      cor='gray', cor_linha='dimgray', label=r'Failed (mean p < $\alpha$)')
    ax.axhline(y=alpha, color=cores['referencia'], linestyle='--', alpha=0.7,
               label=rf'Significance Level ($\alpha$={alpha})')

    ax.set_ylim(0, max(0.15, float(np.max(media + desvio)) + 0.02))
    ax.set_ylabel('p-value (mean ± std over folds)')
    _titulo_barras(ax, titulo)
    ax.legend(loc='upper right')
    fig.tight_layout()
    _finalizar(fig, save, save_name)

def plotar_chi2_p_kfold(reais: list, fakes: list, alpha: float = 0.05, n_bins=None, bin_method='quantile_pooled',
                        save: bool = False, save_name: str = 'chi2_p_kfold', target: int = 1):
    p = metrica_por_fold(reais, fakes, lambda r, f: calcular_chi2(r, f, n_bins, bin_method)[1])
    _plotar_p_kfold(p, f'Chi2 Test p-value by Ring — {len(reais)} folds', alpha, save, save_name, target)

def plotar_ks_kfold(reais: list, fakes: list, alpha: float = 0.05, save: bool = False, save_name: str = 'ks_kfold',
                    target: int = 1):
    p = metrica_por_fold(reais, fakes, calcular_ks_p)
    _plotar_p_kfold(p, f'KS Test p-value by Ring — {len(reais)} folds', alpha, save, save_name, target)

def plotar_ad_kfold(reais: list, fakes: list, alpha: float = 0.05, save: bool = False, save_name: str = 'ad_kfold',
                    target: int = 1):
    p = metrica_por_fold(reais, fakes, calcular_ad_p)
    _plotar_p_kfold(p, f'Anderson-Darling Test p-value by Ring — {len(reais)} folds', alpha, save, save_name, target)
