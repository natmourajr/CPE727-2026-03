"""
Gráficos de um conjunto real × um conjunto sintético.

| Arquivo               | Conteúdo                                                       |
|-----------------------|----------------------------------------------------------------|
| base.py               | Peças comuns: eixo de anéis, histograma, legenda, salvamento    |
| aderencia.py          | Testes de aderência por anel (chi2, KS, Anderson-Darling)       |
| distancias.py         | KL, JS e Wasserstein por anel                                   |
| distribuicoes.py      | Anel, perfil, energia, R_eta e frações E_EM/E_Total, E_EM/E_HAD |
| correlacao.py         | Matrizes de correlação                                          |
| wasserstein_pares.py  | Distâncias de Wasserstein entre pares de eventos                |
| treino.py             | Curvas de treino                                                |
"""
from ..estilo import aplicar_estilo
from ..plot_config import FIGSIZE_PADRAO
from ..stats import *

aplicar_estilo()

from .base import (FIGURES_DIR, HIST_BINS, HIST_CENTRALIZAR_MEDIANA, HIST_PERCENTIL_INFERIOR,
                   HIST_PERCENTIL_SUPERIOR, N_ANEIS, _decorar_eixo_aneis, _finalizar, _frame_barras,
                   _frame_barras_com_diferenca, _limites_hist, _titulo_barras)
from .aderencia import plot_chi2_p, plotar_ad, plotar_chi2, plotar_ks
from .distancias import plotar_js, plotar_js_comparado, plotar_kl, plotar_wd, plotar_wd_comparado
from .distribuicoes import (comparar_perfil_aneis, plotar_anel, plotar_e_hfac, plotar_e_hfac_alt, plotar_energia,
                            plotar_energia_com_hfac_alt, plotar_kde_anel, plotar_qq_energia, plotar_qq_r_eta, plotar_r_eta,
                            plotar_r_eta_com_hfac)
from .correlacao import plotar_correlacao, plotar_correlacao_camadas
from .wasserstein_pares import plot_wasserstein_combined_histogram, plot_wasserstein_distances
from .treino import (carregar_metrica, plot_crit_losses, plot_gen_losses, plot_js_treino, plot_losses_r3gan,
                     plot_losses_bvae)
