# Análise exploratória dos anéis e classificadores de referência simples

Registro, seção 20. Tudo o que é exploração e ajuste usa só o desenvolvimento (treino + validação); o teste entra só na avaliação final e no diagnóstico de ⟨µ⟩ = 300 (rotulado, descritivo).

## Exploração (só desenvolvimento)

| Condição | Σ normalizados (média; mín) | Anel dominante × demais: sem normalizar → normalizados (todos / elétrons / jatos) | Pares com correlação < 0: sem normalizar → normalizados (todos) | Média fora da diagonal (todos) | Componentes para 90 / 95 / 99 % (normalizados) | (z-score) |
|---|---|---|---|---|---|---|
| µ = 0, sem corte | 0.928; 0.673 | EM2.0: -0.05 → -0.16 / -0.02 → -0.08 / +0.01 → -0.13 | 14 % → 19 % | +0.071 → +0.054 | 4 ± 1 / 8 / 31 | 73 ± 1 / 84 / 95 |
| µ = 0, 2σ | 1.000; 1.000 | EM2.0: -0.05 → -0.16 / -0.02 → -0.07 / +0.01 → -0.12 | 16 % → 20 % | +0.072 → +0.055 | 4 / 7 / 23 | 69 / 82 / 95 |
| µ = 250 → 300, sem corte | 0.762; 0.245 | EM2.0: -0.03 → -0.12 / -0.02 → -0.07 / +0.00 → -0.11 | 14 % → 19 % | +0.050 → +0.037 | 10 / 23 ± 1 / 65 ± 1 | 75 / 85 / 96 |
| µ = 250 → 300, 2σ | 1.000; 1.000 | EM2.0: -0.03 → -0.16 / -0.02 → -0.12 / +0.01 → -0.15 | 31 % → 31 % | +0.044 → +0.034 | 7 / 14 / 52 | 74 / 85 ± 1 / 95 |

**SP máximo de validação da regressão logística sobre as k primeiras componentes** (média ± desvio entre os 5 folds da repetição 0; PCA ajustada no treino de cada fold):

| Condição | Entrada da PCA | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 | k = 100 |
|---|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | normalizados | 67,06 ± 1,16 (51 %) | 84,47 ± 0,81 (70 %) | 92,63 ± 0,28 (90 %) | 93,42 ± 0,37 (95 %) | 93,87 ± 0,20 (98 %) | 95,00 ± 0,23 (99 %) | 94,94 ± 0,60 (100 %) |
| µ = 0, sem corte | z-score | 91,50 ± 0,17 (10 %) | 94,36 ± 0,60 (15 %) | 94,60 ± 0,52 (21 %) | 94,55 ± 0,50 (30 %) | 94,51 ± 0,44 (43 %) | 94,62 ± 0,46 (61 %) | 94,93 ± 0,62 (100 %) |
| µ = 0, 2σ | normalizados | 66,93 ± 1,35 (53 %) | 83,24 ± 0,66 (72 %) | 91,55 ± 0,27 (91 %) | 94,62 ± 0,48 (96 %) | 95,48 ± 0,38 (98 %) | 95,90 ± 0,33 (99 %) | 95,73 ± 0,49 (100 %) |
| µ = 0, 2σ | z-score | 92,69 ± 0,42 (10 %) | 94,98 ± 0,48 (15 %) | 95,24 ± 0,53 (22 %) | 95,34 ± 0,50 (31 %) | 95,50 ± 0,41 (45 %) | 95,53 ± 0,42 (64 %) | 95,78 ± 0,58 (100 %) |
| µ = 250 → 300, sem corte | normalizados | 66,97 ± 1,97 (45 %) | 82,97 ± 1,01 (62 %) | 84,45 ± 0,82 (79 %) | 85,57 ± 1,00 (88 %) | 87,35 ± 1,11 (93 %) | 87,62 ± 1,21 (97 %) | 87,40 ± 1,18 (100 %) |
| µ = 250 → 300, sem corte | z-score | 76,88 ± 1,11 (7 %) | 77,28 ± 0,98 (12 %) | 80,42 ± 0,66 (18 %) | 81,64 ± 0,52 (27 %) | 82,54 ± 0,48 (41 %) | 84,40 ± 0,97 (59 %) | 87,40 ± 1,18 (100 %) |
| µ = 250 → 300, 2σ | normalizados | 67,71 ± 1,74 (50 %) | 82,85 ± 1,32 (67 %) | 83,78 ± 0,87 (85 %) | 86,71 ± 1,26 (91 %) | 87,51 ± 1,11 (96 %) | 88,21 ± 0,92 (98 %) | 88,20 ± 1,07 (100 %) |
| µ = 250 → 300, 2σ | z-score | 64,86 ± 1,00 (9 %) | 76,67 ± 1,08 (14 %) | 78,24 ± 0,93 (21 %) | 82,50 ± 1,36 (30 %) | 83,97 ± 0,90 (42 %) | 86,38 ± 1,09 (60 %) | 88,34 ± 0,70 (100 %) |

(Entre parênteses: variância explicada acumulada pelas k componentes.)

**Anéis mais informativos** (desenvolvimento; ponto-bisserial r e informação mútua IM em nats):

| Condição | 5 maiores |r| | 5 maiores IM | Correlação de Spearman entre |r| e IM |
|---|---|---|---|
| µ = 0, sem corte | EM2.3 (-0.51), EM2.4 (-0.49), EM2.5 (-0.48), EM2.0 (+0.45), EM2.6 (-0.43) | EM2.3 (0.22), EM2.4 (0.22), EM2.5 (0.20), HAD1.0 (0.17), EM2.6 (0.16) | 0.93 |
| µ = 0, 2σ | EM2.3 (-0.50), EM2.4 (-0.46), EM2.5 (-0.44), EM2.0 (+0.44), HAD1.0 (-0.43) | EM2.4 (0.24), EM2.5 (0.24), EM2.3 (0.22), HAD1.0 (0.21), EM2.6 (0.20) | 0.96 |
| µ = 250 → 300, sem corte | EM2.3 (-0.43), EM2.0 (+0.41), EM1.0 (+0.41), EM2.2 (-0.40), EM2.4 (-0.37) | EM1.0 (0.12), EM2.3 (0.11), EM2.0 (0.11), EM2.2 (0.10), EM1.63 (0.09) | 0.69 |
| µ = 250 → 300, 2σ | EM2.3 (-0.44), EM1.0 (+0.43), EM2.0 (+0.42), EM2.2 (-0.41), EM2.4 (-0.36) | EM1.0 (0.14), EM2.0 (0.12), EM2.3 (0.11), EM2.2 (0.10), EM2.4 (0.06) | 0.84 |

## Todos os modelos no teste

SP máximo de teste (média ± desvio entre os modelos: 15 = 3 × 5 folds) e P_D / P_F (%) com os limiares calibrados na validação. Redes: configuração fixa (artigo, retreinada na ablação) e ajustada (grid rodada 2, regra do um erro-padrão). Para as referências, a última coluna dá o SP no limiar de SP máximo escolhido na validação (corte usável; as redes só têm o SP máximo do teste).

### µ = 0, sem corte

| Modelo | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F | SP no limiar da val. |
|---|---|---|---|---|---|
| Corte em E_ratio | 83,99 ± 0,00 | 90,8 / 23,3 | 95,5 / 27,3 | 99,3 / 44,7 | 83,74 ± 0,15 |
| Corte em R_had | 73,22 ± 0,00 | 89,1 / 42,0 | 94,3 / 49,5 | 98,6 / 63,2 | 72,89 ± 0,13 |
| Corte em R_η | 80,10 ± 0,00 | 89,8 / 29,8 | 94,8 / 34,2 | 99,2 / 56,9 | 79,75 ± 0,11 |
| Regressão logística | 95,36 ± 0,17 | 90,0 / 5,0 | 95,5 / 6,1 | 98,9 / 9,4 | 95,09 ± 0,21 |
| Baseline (fixa) | 94,09 ± 0,35 | 90,4 / 6,4 | 95,1 / 8,2 | 99,3 / 13,2 |  |
| DeepNN (fixa) | 95,32 ± 0,13 | 90,5 / 4,9 | 95,6 / 6,0 | 99,0 / 9,0 |  |
| DeepNN + Regul. (fixa) | 95,88 ± 0,18 | 90,2 / 4,1 | 95,3 / 5,3 | 98,8 / 7,3 |  |
| AE + Classif. (fixa) | 93,37 ± 1,15 | 90,5 / 7,6 | 95,1 / 9,4 | 99,4 / 15,7 |  |
| Baseline (ajustado) | 95,40 ± 0,13 | 90,5 / 4,9 | 95,8 / 6,1 | 99,1 / 9,2 |  |
| Baseline + BN (ajustado) | 95,77 ± 0,19 | 90,1 / 4,7 | 95,0 / 5,6 | 98,9 / 7,8 |  |
| DeepNN (ajustada) | 95,82 ± 0,20 | 90,2 / 4,3 | 95,2 / 5,5 | 98,8 / 7,4 |  |
| DeepNN + Regul. (ajustada) | 95,88 ± 0,16 | 90,1 / 4,2 | 95,2 / 5,1 | 98,7 / 7,2 |  |
| AE + Classif. (ajustado) | 94,23 ± 0,21 | 90,6 / 6,4 | 95,2 / 7,8 | 99,4 / 12,7 |  |

### µ = 0, 2σ

| Modelo | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F | SP no limiar da val. |
|---|---|---|---|---|---|
| Corte em E_ratio | 83,99 ± 0,00 | 90,8 / 23,3 | 95,5 / 27,3 | 99,3 / 44,7 | 83,74 ± 0,15 |
| Corte em R_had | 73,22 ± 0,00 | 89,1 / 42,0 | 94,3 / 49,5 | 98,6 / 63,2 | 72,89 ± 0,13 |
| Corte em R_η | 80,10 ± 0,00 | 89,8 / 29,8 | 94,8 / 34,2 | 99,2 / 56,9 | 79,75 ± 0,11 |
| Regressão logística | 96,11 ± 0,17 | 90,5 / 4,1 | 95,2 / 4,8 | 99,0 / 7,4 | 95,92 ± 0,12 |
| Baseline (fixa) | 93,46 ± 0,70 | 89,9 / 8,1 | 95,1 / 9,6 | 99,4 / 14,6 |  |
| DeepNN (fixa) | 96,27 ± 0,12 | 90,7 / 3,6 | 94,9 / 4,6 | 99,0 / 6,9 |  |
| DeepNN + Regul. (fixa) | 96,68 ± 0,13 | 90,7 / 3,4 | 95,2 / 4,1 | 98,6 / 5,5 |  |
| AE + Classif. (fixa) | 93,54 ± 1,58 | 89,9 / 7,5 | 95,5 / 9,6 | 99,3 / 15,4 |  |
| Baseline (ajustado) | 96,33 ± 0,18 | 90,5 / 3,6 | 95,0 / 4,6 | 99,0 / 6,8 |  |
| Baseline + BN (ajustado) | 96,51 ± 0,13 | 90,6 / 3,8 | 95,3 / 4,4 | 98,7 / 6,0 |  |
| DeepNN (ajustada) | 96,75 ± 0,13 | 90,3 / 3,4 | 95,0 / 4,1 | 98,5 / 5,3 |  |
| DeepNN + Regul. (ajustada) | 96,82 ± 0,13 | 90,5 / 3,3 | 95,1 / 4,0 | 98,7 / 5,3 |  |
| AE + Classif. (ajustado) | 95,82 ± 0,27 | 89,9 / 4,5 | 95,2 / 5,6 | 99,3 / 9,1 |  |

### µ = 250 → 300, sem corte

| Modelo | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F | SP no limiar da val. |
|---|---|---|---|---|---|
| Corte em E_ratio | 83,04 ± 0,00 | 88,6 / 22,7 | 93,3 / 29,4 | 98,6 / 60,2 | 82,82 ± 0,14 |
| Corte em R_had | 57,26 ± 0,00 | 86,9 / 74,7 | 91,9 / 83,3 | 97,6 / 94,3 | 56,63 ± 0,29 |
| Corte em R_η | 72,03 ± 0,00 | 88,9 / 45,5 | 94,1 / 54,1 | 99,1 / 74,0 | 71,23 ± 0,36 |
| Regressão logística | 84,47 ± 0,14 | 84,5 / 16,6 | 90,7 / 22,3 | 98,3 / 37,3 | 84,14 ± 0,35 |
| Baseline (fixa) | 83,04 ± 0,97 | 85,3 / 19,8 | 91,6 / 26,7 | 98,2 / 42,6 |  |
| DeepNN (fixa) | 84,86 ± 0,39 | 84,9 / 16,1 | 90,7 / 21,5 | 98,4 / 36,0 |  |
| DeepNN + Regul. (fixa) | 86,94 ± 0,31 | 85,6 / 13,3 | 91,8 / 18,3 | 98,2 / 32,4 |  |
| AE + Classif. (fixa) | 82,60 ± 0,73 | 85,6 / 21,0 | 92,4 / 28,7 | 98,5 / 46,4 |  |
| Baseline (ajustado) | 84,70 ± 0,20 | 84,6 / 16,0 | 90,8 / 21,8 | 98,4 / 36,2 |  |
| Baseline + BN (ajustado) | 85,89 ± 0,33 | 85,2 / 14,8 | 91,8 / 20,4 | 98,6 / 36,3 |  |
| DeepNN (ajustada) | 85,90 ± 0,37 | 85,3 / 14,8 | 91,8 / 20,4 | 98,5 / 35,6 |  |
| DeepNN + Regul. (ajustada) | 86,81 ± 0,24 | 85,5 / 13,4 | 91,8 / 18,5 | 98,4 / 32,6 |  |
| AE + Classif. (ajustado) | 84,94 ± 0,39 | 85,2 / 16,0 | 91,6 / 22,6 | 98,2 / 36,7 |  |

### µ = 250 → 300, 2σ

| Modelo | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F | SP no limiar da val. |
|---|---|---|---|---|---|
| Corte em E_ratio | 83,04 ± 0,00 | 88,6 / 22,7 | 93,3 / 29,4 | 98,6 / 60,2 | 82,82 ± 0,14 |
| Corte em R_had | 57,26 ± 0,00 | 86,9 / 74,7 | 91,9 / 83,3 | 97,6 / 94,3 | 56,63 ± 0,29 |
| Corte em R_η | 72,03 ± 0,00 | 88,9 / 45,5 | 94,1 / 54,1 | 99,1 / 74,0 | 71,23 ± 0,36 |
| Regressão logística | 86,08 ± 0,23 | 82,7 / 12,6 | 90,8 / 19,2 | 98,3 / 34,2 | 85,49 ± 0,32 |
| Baseline (fixa) | 83,45 ± 1,27 | 82,7 / 17,8 | 90,5 / 24,2 | 98,2 / 37,9 |  |
| DeepNN (fixa) | 86,79 ± 0,39 | 83,3 / 12,2 | 90,7 / 17,4 | 98,4 / 31,8 |  |
| DeepNN + Regul. (fixa) | 87,77 ± 0,33 | 84,5 / 11,2 | 91,2 / 16,3 | 98,3 / 29,8 |  |
| AE + Classif. (fixa) | 83,25 ± 0,87 | 84,3 / 19,1 | 91,7 / 25,8 | 98,1 / 40,9 |  |
| Baseline (ajustado) | 86,53 ± 0,47 | 82,9 / 12,2 | 90,7 / 18,2 | 98,4 / 32,2 |  |
| Baseline + BN (ajustado) | 87,12 ± 0,24 | 83,2 / 11,6 | 91,2 / 17,2 | 98,3 / 31,8 |  |
| DeepNN (ajustada) | 87,20 ± 0,34 | 83,9 / 11,7 | 91,1 / 17,2 | 98,4 / 30,6 |  |
| DeepNN + Regul. (ajustada) | 87,53 ± 0,17 | 83,9 / 11,5 | 91,3 / 16,5 | 98,3 / 29,9 |  |
| AE + Classif. (ajustado) | 85,61 ± 0,52 | 84,6 / 14,7 | 91,3 / 21,1 | 98,1 / 35,1 |  |

## Comparações pareadas (SP máximo de teste)

Δ = A − B, pareado modelo a modelo (os mesmos 15 folds e sementes) e evento a evento. t pareado com a correção de Nadeau–Bengio (J = 15, ρ = 0.25; heurística aqui) e bootstrap por evento (B = 2000); Holm sobre as 5 comparações de cada condição. Baseline + BN (ajustado) − regressão logística entra como contexto, só com o IC.

| Condição | Comparação | Δ (pontos) | ± (modelos) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | Baseline (fixa) − Regressão logística | -1,28 | 0,42 | 0/15 | [-1,86; -0,66] | 4.2e-04 | 0.003 |
| µ = 0, sem corte | Baseline (ajustado) − Regressão logística | +0,04 | 0,16 | 10/15 | [-0,15; +0,30] | 0.668 | 0.515 |
| µ = 0, sem corte | DeepNN + Regul. (fixa) − Regressão logística | +0,51 | 0,27 | 14/15 | [+0,16; +0,92] | 0.009 | 0.018 |
| µ = 0, sem corte | DeepNN + Regul. (ajustada) − Regressão logística | +0,52 | 0,23 | 15/15 | [+0,13; +0,96] | 0.003 | 0.018 |
| µ = 0, sem corte | Regressão logística − Corte em R_η | +15,26 | 0,17 | 15/15 | [+13,53; +16,96] | 1.4e-23 | 0.003 |
| µ = 0, sem corte | Baseline + BN (ajustado) − Regressão logística | +0,41 | 0,25 | 15/15 | [+0,09; +0,74] | — | — |
| µ = 0, 2σ | Baseline (fixa) − Regressão logística | -2,66 | 0,73 | 0/15 | [-3,37; -1,92] | 4.5e-05 | 0.003 |
| µ = 0, 2σ | Baseline (ajustado) − Regressão logística | +0,22 | 0,21 | 12/15 | [+0,01; +0,42] | 0.084 | 0.040 |
| µ = 0, 2σ | DeepNN + Regul. (fixa) − Regressão logística | +0,56 | 0,21 | 15/15 | [+0,24; +0,90] | 6.4e-04 | 0.003 |
| µ = 0, 2σ | DeepNN + Regul. (ajustada) − Regressão logística | +0,70 | 0,18 | 15/15 | [+0,37; +1,04] | 3.4e-05 | 0.003 |
| µ = 0, 2σ | Regressão logística − Corte em R_η | +16,01 | 0,17 | 15/15 | [+14,23; +17,75] | 5.4e-24 | 0.003 |
| µ = 0, 2σ | Baseline + BN (ajustado) − Regressão logística | +0,40 | 0,15 | 15/15 | [+0,11; +0,70] | — | — |
| µ = 250 → 300, sem corte | Baseline (fixa) − Regressão logística | -1,43 | 1,00 | 0/15 | [-2,10; -0,78] | 0.048 | 0.003 |
| µ = 250 → 300, sem corte | Baseline (ajustado) − Regressão logística | +0,23 | 0,25 | 13/15 | [-0,00; +0,50] | 0.117 | 0.052 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (fixa) − Regressão logística | +2,47 | 0,35 | 15/15 | [+1,85; +3,03] | 1.8e-08 | 0.003 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (ajustada) − Regressão logística | +2,34 | 0,25 | 15/15 | [+1,73; +2,92] | 6.6e-10 | 0.003 |
| µ = 250 → 300, sem corte | Regressão logística − Corte em R_η | +12,44 | 0,14 | 15/15 | [+10,96; +13,98] | 1.1e-23 | 0.003 |
| µ = 250 → 300, sem corte | Baseline + BN (ajustado) − Regressão logística | +1,42 | 0,37 | 15/15 | [+0,96; +1,91] | — | — |
| µ = 250 → 300, 2σ | Baseline (fixa) − Regressão logística | -2,63 | 1,22 | 0/15 | [-3,38; -1,89] | 0.004 | 0.003 |
| µ = 250 → 300, 2σ | Baseline (ajustado) − Regressão logística | +0,45 | 0,50 | 12/15 | [+0,13; +0,76] | 0.133 | 0.007 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (fixa) − Regressão logística | +1,69 | 0,42 | 15/15 | [+1,13; +2,22] | 1.5e-05 | 0.003 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (ajustada) − Regressão logística | +1,44 | 0,26 | 15/15 | [+0,84; +2,04] | 5.6e-07 | 0.003 |
| µ = 250 → 300, 2σ | Regressão logística − Corte em R_η | +14,06 | 0,23 | 15/15 | [+12,55; +15,62] | 3.2e-21 | 0.003 |
| µ = 250 → 300, 2σ | Baseline + BN (ajustado) − Regressão logística | +1,04 | 0,29 | 15/15 | [+0,64; +1,42] | — | — |

**Quanto do ganho das redes sobre o modelo linear sobra depois do ajuste do Baseline** (pontos de SP máximo de teste; G = DeepNN + Regul. ajustada − regressão logística):

| Condição | Baseline fixa − RL | Baseline ajustado − RL | Baseline + BN ajustado − RL | G | Fração de G que o Baseline ajustado já alcança |
|---|---|---|---|---|---|
| µ = 0, sem corte | -1,28 | +0,04 | +0,41 | +0,52 | 8 % |
| µ = 0, 2σ | -2,66 | +0,22 | +0,40 | +0,70 | 31 % |
| µ = 250 → 300, sem corte | -1,43 | +0,23 | +1,42 | +2,34 | 10 % |
| µ = 250 → 300, 2σ | -2,63 | +0,45 | +1,04 | +1,44 | 31 % |

