"""Peças comuns aos gráficos: salvamento, eixo de anéis, histogramas e legendas."""
import os

import numpy as np
import matplotlib.pyplot as plt
import mplhep as mh
import hist

from ..plot_config import REGIOES_CALORIMETRO, COR_REAL, FIGSIZE_PADRAO, FIGSIZE_COM_DIFERENCA, target_color
from ..stats import calcular_metricas_aderencia

N_ANEIS = 100

HIST_PERCENTIL_INFERIOR  = 1     # Percentil do limite inferior do eixo X
HIST_PERCENTIL_SUPERIOR  = 99    # Percentil do limite superior do eixo X
HIST_BINS                = 40    # Número de bins para os histogramas de energia
HIST_CENTRALIZAR_MEDIANA = True  # Se True, o eixo X é simétrico em torno da mediana dos dados reais

# Painel inferior dos histogramas: rótulo e limites do eixo Y
COMPARACOES = {
    "split_ratio": ("Synth. / Real", (0.5, 1.5)),
    "ratio": ("Synth. / Real", (0.5, 1.5)),
    "pull": ("Pull", (-5, 5)),
}

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "outputs", "figures")

ESCALA_JS = 100 / np.sqrt(np.log(2))  # Distância de Jensen-Shannon em % do seu máximo


# =============================================================================
# Salvamento
# =============================================================================
def _finalizar(fig, save: bool, save_name: str):
    """
    Se save=True, grava a figura em outputs/figures/<save_name>.pdf (sobrescreve).
    Depois exibe a figura.
    """
    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIGURES_DIR, f"{save_name}.pdf"), bbox_inches='tight')
    plt.show()


# =============================================================================
# Eixo de Anéis
# =============================================================================
def _decorar_eixo_aneis(ax, x, nomes_regioes: bool):
    """
    Divisões das regiões e ticks do eixo X (índice do anel). Os nomes das regiões ficam
    numa faixa acima da área do plot (coordenadas do eixo), então não dependem do ylim.
    """
    n_aneis = len(x)
    for nome, inicio, fim in REGIOES_CALORIMETRO:
        if inicio >= n_aneis:
            continue
        if inicio > 0:
            ax.axvline(x=inicio + 0.5, color='black', linestyle=':', linewidth=1.5)
        if nomes_regioes:
            ax.text((inicio + min(fim, n_aneis - 1)) / 2 + 1, 1.02, nome, transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontweight='bold', fontsize='small', clip_on=False, color='blue')

    ax.set_xticks([1] + list(np.arange(5, n_aneis + 1, 5)))
    ax.set_xticks(x, minor=True)
    ax.set_xlim(0.5, n_aneis + 0.5)

def _frame_barras(n_aneis: int = N_ANEIS):
    """Figura padrão dos gráficos por anel. Retorna (fig, ax, x). Título: ver _titulo_barras."""
    fig, ax = plt.subplots(figsize=FIGSIZE_PADRAO)
    x = np.arange(1, n_aneis + 1)
    _decorar_eixo_aneis(ax, x, nomes_regioes=True)
    ax.set_xlabel('Ring Index')
    return fig, ax, x

def _frame_barras_com_diferenca():
    """
    Igual a _frame_barras, mas com um painel menor abaixo (eixo X compartilhado) para a
    diferença por anel. Os nomes das regiões ficam só no painel de cima e o rótulo do
    eixo X só no de baixo. Retorna (fig, ax, ax_dif, x).
    """
    fig, (ax, ax_dif) = plt.subplots(2, 1, figsize=FIGSIZE_COM_DIFERENCA, sharex=True,
                                     gridspec_kw={'height_ratios': [3, 1]})
    x = np.arange(1, N_ANEIS + 1)
    _decorar_eixo_aneis(ax, x, nomes_regioes=True)
    _decorar_eixo_aneis(ax_dif, x, nomes_regioes=False)
    ax_dif.set_xlabel('Ring Index')
    return fig, ax, ax_dif, x

def _titulo_barras(ax, titulo: str):
    """Título acima da faixa com os nomes das regiões."""
    ax.set_title(titulo, pad=30)

def _nome_regiao(indice_anel: int) -> str:
    """Região do calorímetro a que o anel pertence."""
    return next((nome for nome, ini, fim in REGIOES_CALORIMETRO if ini <= indice_anel <= fim), 'Unknown')


# =============================================================================
# Histogramas Real × Sintético
# =============================================================================
def _limites_hist(dados_real: np.ndarray):
    """
    Limites do eixo X dos histogramas, pelas configurações HIST_* acima. Com
    HIST_CENTRALIZAR_MEDIANA=True, o range fica simétrico em torno da mediana,
    que fica sempre no centro do histograma.
    """
    p_inf = np.percentile(dados_real, HIST_PERCENTIL_INFERIOR)
    p_sup = np.percentile(dados_real, HIST_PERCENTIL_SUPERIOR)
    if HIST_CENTRALIZAR_MEDIANA:
        mediana    = np.median(dados_real)
        half_width = max(mediana - p_inf, p_sup - mediana)
        lim_inf, lim_sup = mediana - half_width, mediana + half_width
    else:
        lim_inf, lim_sup = p_inf, p_sup

    # Caso degenerado (ex.: R_eta da região HAD3 para elétrons, quase tudo 0): os percentis coincidem e
    # as bordas do histograma ficariam todas iguais, o que o boost-histogram rejeita. Alarga o range em
    # torno do valor central para que haja bins válidos.
    if lim_sup <= lim_inf:
        centro = lim_inf
        meia_largura = max(abs(centro) * 0.1, 1e-6)
        lim_inf, lim_sup = centro - meia_largura, centro + meia_largura
    return lim_inf, lim_sup

def _bordas_hist(dados_real, dados_fake, bins: int, binning: str) -> np.ndarray:
    """
    Bordas dos bins. "largura": largura igual no range de _limites_hist.
    "quantil": aproximadamente o mesmo número de eventos por bin, nos quantis dos dois
    conjuntos juntos, entre HIST_PERCENTIL_INFERIOR e HIST_PERCENTIL_SUPERIOR.
    """
    if binning == "largura":
        return np.linspace(*_limites_hist(dados_real), bins + 1)
    if binning == "quantil":
        quantis = np.linspace(HIST_PERCENTIL_INFERIOR, HIST_PERCENTIL_SUPERIOR, bins + 1) / 100
        return np.unique(np.quantile(np.concatenate([dados_real, dados_fake]), quantis))
    raise ValueError(f"binning deve ser 'largura' ou 'quantil', recebeu {binning!r}")

def _hist_normalizado(dados, bordas, rebin: int):
    """Histograma com área total 1 contando os eventos fora do range, que ficam nos bins de flow."""
    h = hist.Hist(hist.axis.Variable(bordas), storage=hist.storage.Weight())
    h.fill(dados, weight=np.full(len(dados), 1 / len(dados)))
    return h[::hist.rebin(rebin)]

def _ajustar_ticks_flow(ax):
    """Encurta os rótulos de flow (<0.100419) e tira os ticks que ficariam em cima deles."""
    posicoes = ax.get_xticks()
    rotulos = [t.get_text() for t in ax.get_xticklabels()]
    pos_flow = [t for t, r in zip(posicoes, rotulos) if r[:1] in ("<", ">")]
    if not pos_flow:
        return
    folga = 0.15 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    ticks, novos = [], []
    for tick, rotulo in zip(posicoes, rotulos):
        if rotulo[:1] in ("<", ">"):
            ticks.append(tick)
            novos.append(f"{rotulo[0]}{float(rotulo[1:]):.3g}")
        elif all(abs(tick - pos) > folga for pos in pos_flow):
            ticks.append(tick)
            novos.append(rotulo)
    ax.set_xticks(ticks, novos)

def _desenhar_hist(axs, dados_real, dados_fake, xlabel: str, bins: int = HIST_BINS, binning: str = "largura",
                   rebin: int = 1, comparacao: str = "split_ratio", flow: str = "show", target: int = 1):
    """
    Real preenchido e sintético em step (eixos axs[0]) com a comparação abaixo (axs[1]).

    bins: número de bins antes do rebin.
    binning: "largura" ou "quantil" (ver _bordas_hist).
    rebin: junta os bins de `rebin` em `rebin`; precisa dividir `bins`.
    comparacao: "split_ratio", "ratio" ou "pull".
    flow: "show" (mostra os eventos fora do range), "none", "sum" ou "hint".
    """
    if bins % rebin:
        raise ValueError(f"rebin={rebin} precisa dividir bins={bins}")
    if comparacao not in COMPARACOES:
        raise ValueError(f"comparacao deve ser uma de {list(COMPARACOES)}, recebeu {comparacao!r}")
    rotulo_comp, ylim_comp = COMPARACOES[comparacao]

    ax, ax_comp = axs
    bordas = _bordas_hist(dados_real, dados_fake, bins, binning)
    h_real = _hist_normalizado(dados_real, bordas, rebin)
    h_fake = _hist_normalizado(dados_fake, bordas, rebin)

    # binwnorm divide pela largura do bin: é o que mantém o eixo como densidade com larguras diferentes
    mh.histplot(h_real, ax=ax, binwnorm=1, histtype="fill", alpha=0.7, label="Real", flow=flow,
                color=target_color(target)['preenchimento'])
    mh.histplot(h_fake, ax=ax, binwnorm=1, histtype="step", linewidth=2, yerr=True, label="Synthetic", flow=flow,
                color=COR_REAL)
    # h1 = sintético, h2 = real: acima de 1 (ou de 0, no pull), o modelo gera eventos demais naquele bin
    mh.comp.comparison(h_fake, h_real, ax=ax_comp, xlabel=xlabel, h1_label="Synth.", h2_label="Real",
                       comparison=comparacao, comparison_ylabel=rotulo_comp, comparison_ylim=ylim_comp,
                       color=COR_REAL, flow=flow)

    ax.set_xlabel("")
    ax.set_ylabel("Density")
    if flow == "none":
        ax.set_xlim(bordas[0], bordas[-1])
    _ajustar_ticks_flow(ax_comp)
    ax.tick_params(labelbottom=False)

def _marcas_aderencia(ax, dados_real, dados_fake, chi2_p: bool = False):
    """
    Métricas de aderência na legenda: círculo verde (passou) ou x vermelho.
    chi2_p=False mostra chi2/dof (passa se <= 2); True mostra o p-valor do chi2 (passa se > 0.05).
    """
    metricas = calcular_metricas_aderencia(dados_real, dados_fake)
    if chi2_p:
        chi2 = (f"{metricas['chi2_pvalue']:.2f}", r"$\chi^2 p$", metricas['chi2_pvalue'] > 0.05)
    else:
        chi2 = (f"{metricas['chi2_reduced']:.2f}", r"$\chi^2$/dof", metricas['chi2_reduced'] <= 2.0)
    for valor, rotulo, passou in [
        chi2,
        (f"{metricas['ks_pvalue']:.1e}", "KS p", metricas['ks_pvalue'] > 0.05),
        (f"{metricas['ad_pvalue']:.1e}", "AD p", metricas['ad_pvalue'] > 0.05),
    ]:
        ax.plot([], [], 'o' if passou else 'x', color='green' if passou else 'red', markersize=8,
                markeredgewidth=2, label=f"{rotulo} = {valor}")

def _eixos_comparacao(fig, celula):
    """Divide uma célula de GridSpec em histograma (acima) e comparação (abaixo)."""
    interno = celula.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.07)
    ax = fig.add_subplot(interno[0])
    return ax, fig.add_subplot(interno[1], sharex=ax)

def _painel_hist(fig, celula, dados_real, dados_fake, xlabel: str, titulo: str = None, titulo_legenda: str = None,
                 amostras_na_legenda: bool = True, metricas: bool = True, chi2_p: bool = False, loc: str = "best",
                 **opcoes_hist):
    """
    Um painel completo numa célula de GridSpec: histograma, comparação, métricas e legenda.
    opcoes_hist: bins, binning, rebin, comparacao, flow e target (ver _desenhar_hist).
    amostras_na_legenda=False lista só as métricas (Real e Synthetic ficam em _painel_chave).
    """
    ax, ax_comp = _eixos_comparacao(fig, celula)
    _desenhar_hist((ax, ax_comp), dados_real, dados_fake, xlabel, **opcoes_hist)
    if metricas:
        _marcas_aderencia(ax, dados_real, dados_fake, chi2_p)

    handles, rotulos = ax.get_legend_handles_labels()
    amostras = [i for i, r in enumerate(rotulos) if r in ("Real", "Synthetic")] if amostras_na_legenda else []
    outros = [i for i, r in enumerate(rotulos) if r not in ("Real", "Synthetic")]
    ordem = amostras + outros
    ax.legend([handles[i] for i in ordem], [rotulos[i] for i in ordem], loc=loc, title=titulo_legenda)
    mh.yscale_legend(ax, soft_fail=True)
    if titulo:
        ax.set_title(titulo)
    return ax, ax_comp

def _painel_chave(ax, target: int = 1):
    """Painel só com a chave de leitura de um grid cujos painéis listam apenas as métricas."""
    ax.axis("off")
    ax.fill_between([], [], color=target_color(target)['preenchimento'], alpha=0.7, label="Real")
    ax.plot([], [], color=COR_REAL, linewidth=2, label="Synthetic")
    ax.plot([], [], 'o', color='green', label="Metric within threshold")
    ax.plot([], [], 'x', color='red', markeredgewidth=2, label="Metric beyond threshold")
    ax.legend(loc="center", fontsize="large")

def _figura_hist(dados_real, dados_fake, xlabel: str, titulo: str, save: bool, save_name: str, **opcoes_painel):
    """Uma figura com um único painel de _painel_hist."""
    fig = plt.figure(figsize=FIGSIZE_PADRAO)
    _painel_hist(fig, fig.add_gridspec(1, 1, top=0.92)[0], dados_real, dados_fake, xlabel, titulo=titulo, **opcoes_painel)
    _finalizar(fig, save, save_name)
