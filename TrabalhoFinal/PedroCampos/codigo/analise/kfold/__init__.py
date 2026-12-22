"""
Análise de treinos k-fold: cada fold gera tantos eventos sintéticos quanto a sua
validação e é comparado com ela.

Uso típico no notebook:
    rings, particoes = carregar_reais_kfold(pasta_kfold)
    reais = [rings[val_idx] for _, val_idx in particoes]
    fakes = gerar_sinteticos_folds(pasta_kfold, [r.shape[0] for r in reais])
    plotar_js_kfold(reais, fakes, y_lim=20)
    plotar_js_comparado_kfold(rings, particoes, fakes)

| Arquivo               | Conteúdo                                                       |
|-----------------------|----------------------------------------------------------------|
| dados.py              | Carrega reais e partições, gera sintéticos, métrica por fold    |
| metricas.py           | Barras por anel: média ± desvio entre folds                     |
| distribuicoes.py      | Histogramas com todos os folds sobrepostos                      |
| por_fold.py           | Investigação fold a fold: histogramas e QQ-plots                |
| correlacao.py         | Matrizes de correlação, uma linha por fold                      |
| wasserstein_pares.py  | Distâncias de Wasserstein entre pares de eventos                |
| energia_total.py      | Soma da energia total (soma dos anéis): resumo e histograma     |
"""
from .dados import carregar_config_kfold, carregar_reais_kfold, carregar_reais_kfold_, gerar_sinteticos_folds, metrica_por_fold, reais_val_folds
from .metricas import (plotar_ad_kfold, plotar_chi2_p_kfold, plotar_js_comparado_kfold, plotar_js_kfold,
                       plotar_ks_kfold, plotar_wd_comparado_kfold)
from .distribuicoes import (CRITERIOS_ADERENCIA, plotar_anel_kfold, plotar_e_hfac_alt_kfold, plotar_e_hfac_kfold,
                            plotar_energia_com_hfac_alt_kfold, plotar_energia_kfold, plotar_r_eta_com_hfac_kfold,
                            plotar_r_eta_kfold)
from .por_fold import (N_QUANTIS_QQ, plotar_e_hfac_alt_fold, plotar_e_hfac_fold, plotar_energia_fold_regiao,
                       plotar_energia_regiao_kfolds, plotar_qq_energia_fold_regiao, plotar_qq_r_eta_fold_regiao,
                       plotar_r_eta_fold_regiao, plotar_r_eta_regiao_kfolds)
from .correlacao import plotar_correlacao_camadas_kfold, plotar_correlacao_kfold
from .wasserstein_pares import COMPARACOES_WASS, calcular_hist_wass_pairs, plotar_wass_pairs_kfold
from .energia_total import calcular_soma_energia, plotar_soma_energia_kfold, resumo_soma_energia_kfold
