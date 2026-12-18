# analise

Métricas estatísticas e gráficos para comparar eventos reais e sintéticos.

Quase todas as funções recebem duas matrizes `(n_eventos, 100)` em valores
físicos, isto é, já desnormalizadas: `real_matrix` e `fake_matrix`. Elas vêm de
`get_real_data` e `gerar_dados_sinteticos`, em [utils.py](../utils.py).

```
analise/
├── plot_config.py        regiões do calorímetro, cores, bins e tamanhos das figuras
├── estilo.py             estilo de todos os gráficos: ATLAS (mplhep) e ajustes
├── stats.py              cálculo das métricas, sem gráficos
├── visualisation/        um conjunto real × um conjunto sintético
│   ├── base.py           peças comuns: eixo de anéis, histograma, legenda, salvamento
│   ├── aderencia.py      chi2, KS e Anderson-Darling por anel
│   ├── distancias.py     KL, JS e Wasserstein por anel
│   ├── distribuicoes.py  anel, perfil, energia, R_eta, E_EM/E_Total, E_EM/E_HAD
│   ├── correlacao.py     matrizes de correlação
│   ├── wasserstein_pares.py
│   └── treino.py         curvas de treino
├── kfold/                treinos k-fold: comparação por fold
│   ├── dados.py          reais, partições, sintéticos, métrica por fold
│   ├── metricas.py       barras por anel: média ± desvio entre folds
│   ├── distribuicoes.py  histogramas com todos os folds sobrepostos
│   ├── por_fold.py       investigação fold a fold: histogramas e QQ-plots
│   ├── correlacao.py     matrizes de correlação, uma linha por fold
│   └── wasserstein_pares.py
└── calc_wass_pairs.py    script: distâncias de Wasserstein entre pares de eventos
```

## Onde mudar cada coisa

| Quero mudar | Arquivo |
|---|---|
| Fontes, ticks, legendas, grid de todos os gráficos | [estilo.py](estilo.py) |
| Tamanho das figuras, cores, regiões | [plot_config.py](plot_config.py) |
| Eixo de anéis, histograma real × sintético, legenda de aderência | [visualisation/base.py](visualisation/base.py) |
| Cálculo de uma métrica | [stats.py](stats.py) |

Importar `analise.visualisation` ou `analise.kfold` aplica o estilo ATLAS. `analise.stats` e
`analise.plot_config`, usados no treino, não carregam os gráficos nem o `mplhep`.

Importe as funções dos pacotes, como antes (`from analise.visualisation import plotar_js`,
`from analise.kfold import plotar_js_kfold`). Em notebooks, `importlib.reload(analise.visualisation)`
não recarrega os arquivos internos do pacote. Ao editar o módulo, use `%load_ext autoreload` e
`%autoreload 2` no início do notebook, ou reinicie o kernel.

## Regiões do calorímetro

Os 100 anéis são agrupados por camada em `REGIOES_CALORIMETRO`:

| Camada | Anéis |
|---|---|
| PS | 0–7 |
| EM1 | 8–71 |
| EM2 | 72–79 |
| EM3 | 80–87 |
| HAD1 | 88–91 |
| HAD2 | 92–95 |
| HAD3 | 96–99 |

## Opções dos histogramas

`plotar_anel`, `plotar_energia`, `plotar_r_eta`, as frações de energia, as versões `_com_hfac` e as
funções fold a fold de `kfold/por_fold.py` aceitam:

| Argumento | Padrão | Valores |
|---|---|---|
| `bins` | `HIST_BINS` (40) | Número de bins antes do rebin |
| `binning` | `"largura"` | `"largura"` ou `"quantil"` (mesmo número de eventos por bin, aproximadamente) |
| `rebin` | `1` | Junta os bins de n em n; precisa dividir `bins` |
| `comparacao` | `"split_ratio"` | `"split_ratio"`, `"ratio"` ou `"pull"` |
| `flow` | `"show"` | `"show"`, `"none"`, `"sum"` ou `"hint"` |

A área total é 1 contando os eventos fora do eixo. Os histogramas com todos os folds de
`kfold/distribuicoes.py` continuam com steps sobrepostos e não têm essas opções.

## Métricas ([stats.py](stats.py))

| Função | Resultado |
|---|---|
| `calcular_kl` | Divergência KL por anel (histogramas de `N_BINS_DEFAULT` bins) |
| `calcular_js` | Divergência de Jensen-Shannon por anel |
| `calcular_wd` | Distância de Wasserstein por anel |
| `chi2_between_histograms` | Teste χ² entre os histogramas de um anel |
| `calcular_metricas_aderencia` | χ²/dof, Kolmogorov-Smirnov e Anderson-Darling entre duas amostras 1D |
| `calcular_correlacao` | Matriz de correlação entre colunas (Spearman por padrão, ou Pearson) |
| `calcular_correlacao_camadas` | Matriz de correlação entre as energias das camadas (7x7) |
| `calcular_energia` | Energia de cada evento em cada camada (dicionário camada → array) |
| `calcular_r_eta` | R_η por camada: energia na janela 3x3 (anéis 0–1) dividida pela energia na janela 7x7 (anéis 0–3) |
| `calcular_e_hfac` | Fração eletromagnética: energia EM (anéis 0–87) dividida pela total |
| `calcular_e_hfac_alt` | Energia EM dividida pela hadrônica (anéis 88–99) |
| `compute_wasserstein_distribution` | Distâncias de Wasserstein entre todos os pares de eventos de dois conjuntos |

`calcular_js` também é usada no treino, para a métrica de validação
`val_js_mean` da `WGAN_GP`.

## Gráficos ([visualisation/](visualisation/))

| Grupo | Funções |
|---|---|
| Divergências por anel | `plotar_kl`, `plotar_js`, `plotar_wd` |
| Testes de aderência por anel | `plotar_chi2`, `plot_chi2_p`, `plotar_ks`, `plotar_ad` |
| Distribuição de um anel | `plotar_anel`, `plotar_kde_anel` |
| Perfil médio dos anéis | `comparar_perfil_aneis` |
| Grandezas físicas | `plotar_energia`, `plotar_r_eta`, `plotar_e_hfac`, `plotar_e_hfac_alt`, `plotar_energia_com_hfac_alt`, `plotar_r_eta_com_hfac` |
| QQ-plots | `plotar_qq_energia`, `plotar_qq_r_eta` |
| Matrizes de correlação | `plotar_correlacao`, `plotar_correlacao_camadas` (versões por fold em [kfold/correlacao.py](kfold/correlacao.py): `plotar_correlacao_kfold`, `plotar_correlacao_camadas_kfold`) |
| Distâncias entre pares de eventos | `plot_wasserstein_distances`, `plot_wasserstein_combined_histogram` |

Exemplo:

```python
from analise.visualisation import plotar_js, comparar_perfil_aneis

plotar_js(real_matrix, fake_matrix)
comparar_perfil_aneis(real_matrix, fake_matrix)
```

## Scripts

**`python -m analise.calc_wass_pairs --fold N`** — para um fold de um treino k-fold
(`nome_experimento`, no início de `main()`; sem `--fold`, usa o fold 0), compara
a validação inteira do fold com o mesmo número de sintéticos gerados pelo modelo
do fold. Para rodar todos os folds em paralelo no Slurm, use
[scripts/submit_wass_pairs_array.sh](../scripts/submit_wass_pairs_array.sh). Calcula a
distância de Wasserstein-1 entre os perfis de energia de **todos** os pares de
eventos (sem sorteio): cada evento é um perfil sobre os 100 anéis (eixo único,
distância 1 entre anéis vizinhos), e W1 = Σ|F_p − F_q| sobre as somas
acumuladas, usando os anéis negativos como estão. Grava em
`MNT_DIR/wass_pairs/<nome_experimento>/fold_XX/` (`MNT_DIR` em
[config.py](../config.py)):

- `real_vs_real.npy` — pares i < j (~1,2 GB por fold)
- `real_vs_synthetic.npy` — todos os pares, sintético no laço externo (~2,3 GB por fold)
- `synthetic_vs_synthetic.npy` — pares i < j (~1,2 GB por fold)

Pico de memória ~7 GB (sint × real); o job do Slurm pede 12 GB. Esses arquivos alimentam `calcular_hist_wass_pairs` e `plotar_wass_pairs_kfold`
([kfold/wasserstein_pares.py](kfold/wasserstein_pares.py), grid com todos os folds), além de
`plot_wasserstein_distances` e `plot_wasserstein_combined_histogram`.
