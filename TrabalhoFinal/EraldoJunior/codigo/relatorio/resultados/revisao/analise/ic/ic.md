# Incerteza do teste: bootstrap por evento (revisão, item 2)

Duas incertezas diferentes. **± (folds)**: desvio entre os 5 modelos (variação do treino), o que as tabelas do artigo mostram. **EP bootstrap / IC 95 %**: variação devida ao conjunto de teste ser finito (reamostragem de eventos inteiros, B = 2000), que o ± não inclui porque os 5 modelos são avaliados no mesmo teste. **EP binomial** = √(P_F(1 − P_F)/n_jatos), conta de um modelo só, para conferência. P_F no mesmo P_D: limiar ajustado no próprio teste (diagnóstico, como em `analyze_same_pd.py`).

## artigo (configuração fixa) — `results/<condição>`

### µ = 0, sem corte (2324 clusters de teste, 784 jatos, 1756 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 94,00 ± 0,41 | 0,54 | [93,00; 95,12] | 0.9682 [0.9586; 0.9768] | 6,48 [4,85; 8,12] | 0,88 | ≈ 51 |
| DeepNN | 95,32 ± 0,20 | 0,46 | [94,48; 96,27] | 0.9758 [0.9676; 0.9833] | 4,59 [3,19; 6,04] | 0,75 | ≈ 36 |
| DeepNN + Regul. (BN + dropout + L2) | 95,89 ± 0,18 | 0,44 | [95,03; 96,77] | 0.9809 [0.9741; 0.9872] | 3,85 [2,69; 5,09] | 0,69 | ≈ 30 |
| AE + Classif. | 93,76 ± 0,28 | 0,55 | [92,80; 94,93] | 0.9648 [0.9547; 0.9742] | 6,89 [5,22; 8,77] | 0,90 | ≈ 54 |

### µ = 0, 2σ (2324 clusters de teste, 784 jatos, 1756 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 93,17 ± 0,38 | 0,58 | [92,11; 94,37] | 0.9626 [0.9522; 0.9716] | 8,37 [6,57; 10,36] | 0,99 | ≈ 66 |
| DeepNN | 96,31 ± 0,15 | 0,43 | [95,47; 97,20] | 0.9826 [0.9757; 0.9888] | 3,52 [2,37; 4,88] | 0,66 | ≈ 28 |
| DeepNN + Regul. (BN + dropout + L2) | 96,72 ± 0,13 | 0,40 | [95,99; 97,55] | 0.9858 [0.9799; 0.9909] | 3,37 [2,27; 4,58] | 0,64 | ≈ 26 |
| AE + Classif. | 93,55 ± 0,47 | 0,55 | [92,58; 94,73] | 0.9654 [0.9558; 0.9744] | 7,30 [5,65; 9,08] | 0,93 | ≈ 57 |

### µ = 250 → 300, sem corte (3753 clusters de teste, 1304 jatos, 2855 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 82,97 ± 1,21 | 0,61 | [81,89; 84,29] | 0.9043 [0.8938; 0.9145] | 25,00 [22,33; 27,56] | 1,20 | ≈ 326 |
| DeepNN | 84,76 ± 0,33 | 0,60 | [83,72; 86,10] | 0.9191 [0.9086; 0.9288] | 20,97 [18,48; 23,36] | 1,13 | ≈ 273 |
| DeepNN + Regul. (BN + dropout + L2) | 86,94 ± 0,33 | 0,55 | [85,98; 88,15] | 0.9316 [0.9219; 0.9404] | 16,50 [14,45; 18,62] | 1,03 | ≈ 215 |
| AE + Classif. | 82,60 ± 0,72 | 0,61 | [81,59; 83,99] | 0.8990 [0.8877; 0.9093] | 24,85 [22,29; 27,33] | 1,20 | ≈ 324 |

### µ = 250 → 300, 2σ (3753 clusters de teste, 1304 jatos, 2855 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 82,56 ± 1,91 | 0,61 | [81,53; 83,91] | 0.8973 [0.8865; 0.9078] | 25,17 [22,64; 27,62] | 1,20 | ≈ 328 |
| DeepNN | 86,73 ± 0,37 | 0,57 | [85,75; 87,98] | 0.9321 [0.9221; 0.9410] | 16,95 [14,81; 19,03] | 1,04 | ≈ 221 |
| DeepNN + Regul. (BN + dropout + L2) | 87,95 ± 0,31 | 0,54 | [86,99; 89,12] | 0.9415 [0.9325; 0.9496] | 14,60 [12,68; 16,65] | 0,98 | ≈ 190 |
| AE + Classif. | 83,12 ± 1,28 | 0,59 | [82,13; 84,45] | 0.9033 [0.8927; 0.9132] | 23,97 [21,54; 26,30] | 1,18 | ≈ 313 |

## grid rodada 1 (regra 1 EP) — `results/grid/<condição>`

### µ = 0, sem corte (2324 clusters de teste, 784 jatos, 1756 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 95,30 ± 0,07 | 0,47 | [94,45; 96,27] | 0.9743 [0.9656; 0.9822] | 4,87 [3,43; 6,44] | 0,77 | ≈ 38 |
| DeepNN | 95,71 ± 0,26 | 0,45 | [94,87; 96,60] | 0.9777 [0.9699; 0.9848] | 4,26 [2,99; 5,60] | 0,72 | ≈ 33 |
| DeepNN + Regul. (BN + dropout + L2) | 96,09 ± 0,24 | 0,42 | [95,29; 96,94] | 0.9804 [0.9734; 0.9872] | 4,01 [2,79; 5,24] | 0,70 | ≈ 31 |
| AE + Classif. | 94,05 ± 0,18 | 0,55 | [93,06; 95,22] | 0.9689 [0.9595; 0.9776] | 6,68 [5,01; 8,49] | 0,89 | ≈ 52 |

Com os limiares da validação (o ponto de operação usável), P_D / P_F no teste, % [IC 95 %]:

| Modelo | Tight | Medium | Loose |
|---|---|---|---|
| Baseline | 89,8 [88,4; 91,2] / 4,85 [3,41; 6,32] | 96,0 [95,0; 96,9] / 6,51 [4,88; 8,22] | 99,1 [98,7; 99,6] / 9,44 [7,48; 11,54] |
| DeepNN | 90,8 [89,5; 92,0] / 4,36 [3,07; 5,71] | 95,4 [94,5; 96,3] / 5,48 [4,04; 6,99] | 98,8 [98,3; 99,2] / 7,93 [6,25; 9,85] |
| DeepNN + Regul. (BN + dropout + L2) | 89,3 [88,0; 90,5] / 3,98 [2,80; 5,20] | 95,0 [94,1; 95,9] / 4,90 [3,59; 6,34] | 98,8 [98,4; 99,2] / 7,19 [5,58; 8,99] |
| AE + Classif. | 90,5 [89,1; 91,9] / 6,89 [5,19; 8,71] | 95,1 [94,1; 96,1] / 8,14 [6,27; 10,14] | 99,4 [99,0; 99,7] / 13,11 [10,83; 15,52] |

### µ = 0, 2σ (2324 clusters de teste, 784 jatos, 1756 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 96,10 ± 0,12 | 0,44 | [95,28; 97,04] | 0.9814 [0.9744; 0.9877] | 3,90 [2,68; 5,31] | 0,69 | ≈ 31 |
| DeepNN | 96,60 ± 0,14 | 0,42 | [95,84; 97,47] | 0.9847 [0.9783; 0.9902] | 3,37 [2,26; 4,73] | 0,64 | ≈ 26 |
| DeepNN + Regul. (BN + dropout + L2) | 96,72 ± 0,10 | 0,40 | [96,02; 97,58] | 0.9860 [0.9800; 0.9912] | 3,24 [2,07; 4,48] | 0,63 | ≈ 25 |
| AE + Classif. | 95,53 ± 0,17 | 0,47 | [94,66; 96,48] | 0.9765 [0.9687; 0.9835] | 5,18 [3,72; 6,72] | 0,79 | ≈ 41 |

Com os limiares da validação (o ponto de operação usável), P_D / P_F no teste, % [IC 95 %]:

| Modelo | Tight | Medium | Loose |
|---|---|---|---|
| Baseline | 90,5 [89,2; 91,8] / 4,01 [2,74; 5,39] | 95,0 [94,0; 95,9] / 5,13 [3,74; 6,69] | 99,3 [98,9; 99,6] / 7,53 [5,81; 9,39] |
| DeepNN | 90,5 [89,2; 91,7] / 3,44 [2,30; 4,78] | 95,2 [94,3; 96,2] / 4,34 [3,01; 5,83] | 98,8 [98,2; 99,2] / 5,66 [4,21; 7,41] |
| DeepNN + Regul. (BN + dropout + L2) | 90,9 [89,6; 92,1] / 3,29 [2,12; 4,55] | 95,5 [94,5; 96,3] / 3,88 [2,61; 5,22] | 98,7 [98,2; 99,1] / 5,54 [4,05; 7,21] |
| AE + Classif. | 89,7 [88,3; 90,9] / 5,15 [3,72; 6,69] | 95,4 [94,5; 96,2] / 6,15 [4,59; 7,88] | 99,4 [99,0; 99,6] / 9,80 [7,82; 11,80] |

### µ = 250 → 300, sem corte (3753 clusters de teste, 1304 jatos, 2855 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 84,56 ± 0,13 | 0,61 | [83,51; 85,89] | 0.9192 [0.9090; 0.9288] | 21,41 [18,68; 23,83] | 1,14 | ≈ 279 |
| DeepNN | 85,92 ± 0,88 | 0,56 | [84,92; 87,12] | 0.9220 [0.9123; 0.9312] | 18,36 [16,42; 20,66] | 1,07 | ≈ 239 |
| DeepNN + Regul. (BN + dropout + L2) | 86,59 ± 0,73 | 0,55 | [85,65; 87,86] | 0.9323 [0.9232; 0.9407] | 17,06 [14,88; 19,44] | 1,04 | ≈ 222 |
| AE + Classif. | 84,95 ± 0,25 | 0,59 | [83,90; 86,27] | 0.9212 [0.9114; 0.9308] | 20,83 [18,13; 23,19] | 1,12 | ≈ 272 |

Com os limiares da validação (o ponto de operação usável), P_D / P_F no teste, % [IC 95 %]:

| Modelo | Tight | Medium | Loose |
|---|---|---|---|
| Baseline | 84,8 [83,4; 86,3] / 16,50 [14,61; 18,53] | 90,8 [89,8; 91,9] / 22,25 [20,17; 24,39] | 98,4 [97,9; 98,8] / 36,60 [34,07; 39,18] |
| DeepNN | 85,6 [84,4; 86,8] / 15,17 [13,46; 17,02] | 92,2 [91,3; 93,1] / 21,15 [19,18; 23,15] | 98,6 [98,2; 99,0] / 36,81 [34,42; 39,18] |
| DeepNN + Regul. (BN + dropout + L2) | 85,5 [84,2; 86,7] / 13,80 [12,15; 15,55] | 92,1 [91,1; 93,0] / 19,22 [17,28; 21,19] | 98,0 [97,6; 98,5] / 31,96 [29,56; 34,24] |
| AE + Classif. | 84,9 [83,5; 86,3] / 15,86 [14,06; 17,80] | 92,0 [91,0; 93,0] / 23,19 [21,04; 25,48] | 98,3 [97,9; 98,8] / 37,73 [35,23; 40,14] |

### µ = 250 → 300, 2σ (3753 clusters de teste, 1304 jatos, 2855 eventos)

| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |
|---|---|---|---|---|---|---|---|
| Baseline | 86,20 ± 0,25 | 0,59 | [85,17; 87,46] | 0.9303 [0.9204; 0.9394] | 17,98 [15,69; 20,17] | 1,06 | ≈ 234 |
| DeepNN | 87,07 ± 0,22 | 0,55 | [86,07; 88,25] | 0.9338 [0.9245; 0.9422] | 16,29 [14,25; 18,32] | 1,02 | ≈ 212 |
| DeepNN + Regul. (BN + dropout + L2) | 87,55 ± 0,29 | 0,54 | [86,60; 88,74] | 0.9396 [0.9306; 0.9479] | 15,26 [13,17; 17,58] | 1,00 | ≈ 199 |
| AE + Classif. | 85,52 ± 0,43 | 0,59 | [84,49; 86,82] | 0.9251 [0.9154; 0.9340] | 19,34 [16,87; 21,71] | 1,09 | ≈ 252 |

Com os limiares da validação (o ponto de operação usável), P_D / P_F no teste, % [IC 95 %]:

| Modelo | Tight | Medium | Loose |
|---|---|---|---|
| Baseline | 82,6 [81,1; 84,1] / 12,48 [10,90; 14,26] | 90,9 [89,8; 91,9] / 18,80 [16,80; 20,87] | 98,3 [97,8; 98,7] / 32,24 [29,82; 34,63] |
| DeepNN | 83,8 [82,5; 85,2] / 12,22 [10,68; 13,96] | 91,1 [90,1; 92,1] / 17,21 [15,33; 19,20] | 98,4 [97,9; 98,8] / 30,92 [28,52; 33,22] |
| DeepNN + Regul. (BN + dropout + L2) | 83,9 [82,6; 85,3] / 11,23 [9,69; 12,93] | 90,9 [89,9; 91,9] / 16,50 [14,67; 18,50] | 98,1 [97,6; 98,5] / 29,59 [27,25; 31,85] |
| AE + Classif. | 84,4 [83,0; 85,8] / 15,02 [13,26; 16,88] | 91,0 [89,9; 92,0] / 20,58 [18,49; 22,74] | 98,0 [97,5; 98,5] / 34,39 [31,75; 36,83] |

## Diferenças pareadas (A − B)

Holm dentro de cada (rodada, condição, métrica), sobre as 4 comparações de `paired_test.py`.

| Rodada | Condição | Métrica | Comparação | Δ | ± (folds) | Δ > 0 | IC 95 % | p t corr. (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| results | µ = 0, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +1,88 | 0,49 | 5/5 | [+1,20; +2,50] | 0.015 | 0.002 |
| results | µ = 0, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0127 | 0.0020 | 5/5 | [+0.0068; +0.0190] | 0.003 | 0.002 |
| results | µ = 0, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -2,63 | 0,34 | 0/5 | [-3,75; -1,46] | 0.001 | 0.002 |
| results | µ = 0, sem corte | sp_max | DeepNN − Baseline | +1,32 | 0,58 | 5/5 | [+0,79; +1,85] | 0.054 | 0.002 |
| results | µ = 0, sem corte | auc | DeepNN − Baseline | +0.0076 | 0.0025 | 5/5 | [+0.0030; +0.0124] | 0.033 | 0.009 |
| results | µ = 0, sem corte | pf_same_pd_tight | DeepNN − Baseline | -1,89 | 0,45 | 0/5 | [-2,85; -0,81] | 0.010 | 0.002 |
| results | µ = 0, sem corte | sp_max | AE + Classif. − Baseline | -0,24 | 0,49 | 2/5 | [-0,73; +0,30] | 0.500 | 0.397 |
| results | µ = 0, sem corte | auc | AE + Classif. − Baseline | -0.0034 | 0.0017 | 0/5 | [-0.0082; +0.0014] | 0.038 | 0.170 |
| results | µ = 0, sem corte | pf_same_pd_tight | AE + Classif. − Baseline | +0,41 | 0,26 | 4/5 | [-0,47; +1,43] | 0.080 | 0.339 |
| results | µ = 0, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0,56 | 0,14 | 5/5 | [+0,20; +0,86] | 0.015 | 0.006 |
| results | µ = 0, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0051 | 0.0018 | 5/5 | [+0.0014; +0.0091] | 0.033 | 0.012 |
| results | µ = 0, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -0,74 | 0,19 | 0/5 | [-1,49; -0,05] | 0.010 | 0.078 |
| results | µ = 0, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +3,55 | 0,47 | 5/5 | [+2,63; +4,41] | 0.001 | 0.002 |
| results | µ = 0, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0231 | 0.0030 | 5/5 | [+0.0168; +0.0300] | 0.001 | 0.002 |
| results | µ = 0, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -5,00 | 0,83 | 0/5 | [-6,52; -3,67] | 0.003 | 0.002 |
| results | µ = 0, 2σ | sp_max | DeepNN − Baseline | +3,14 | 0,43 | 5/5 | [+2,32; +3,94] | 0.001 | 0.002 |
| results | µ = 0, 2σ | auc | DeepNN − Baseline | +0.0200 | 0.0032 | 5/5 | [+0.0138; +0.0267] | 0.002 | 0.002 |
| results | µ = 0, 2σ | pf_same_pd_tight | DeepNN − Baseline | -4,85 | 0,65 | 0/5 | [-6,35; -3,47] | 0.001 | 0.002 |
| results | µ = 0, 2σ | sp_max | AE + Classif. − Baseline | +0,38 | 0,65 | 3/5 | [-0,03; +0,90] | 0.432 | 0.073 |
| results | µ = 0, 2σ | auc | AE + Classif. − Baseline | +0.0027 | 0.0037 | 4/5 | [-0.0019; +0.0075] | 0.329 | 0.237 |
| results | µ = 0, 2σ | pf_same_pd_tight | AE + Classif. − Baseline | -1,07 | 0,78 | 0/5 | [-1,87; -0,41] | 0.219 | 0.002 |
| results | µ = 0, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0,41 | 0,19 | 5/5 | [+0,08; +0,76] | 0.068 | 0.028 |
| results | µ = 0, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0031 | 0.0022 | 5/5 | [+0.0006; +0.0061] | 0.197 | 0.028 |
| results | µ = 0, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -0,15 | 0,28 | 2/5 | [-0,65; +0,30] | 0.456 | 0.489 |
| results | µ = 250 → 300, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +3,97 | 1,23 | 5/5 | [+3,18; +4,77] | 0.026 | 0.002 |
| results | µ = 250 → 300, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0272 | 0.0132 | 5/5 | [+0.0200; +0.0346] | 0.111 | 0.002 |
| results | µ = 250 → 300, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -8,50 | 3,22 | 0/5 | [-10,41; -6,61] | 0.051 | 0.002 |
| results | µ = 250 → 300, sem corte | sp_max | DeepNN − Baseline | +1,79 | 1,47 | 5/5 | [+1,12; +2,52] | 0.289 | 0.002 |
| results | µ = 250 → 300, sem corte | auc | DeepNN − Baseline | +0.0147 | 0.0126 | 5/5 | [+0.0089; +0.0203] | 0.312 | 0.002 |
| results | µ = 250 → 300, sem corte | pf_same_pd_tight | DeepNN − Baseline | -4,03 | 3,81 | 0/5 | [-5,67; -2,39] | 0.379 | 0.002 |
| results | µ = 250 → 300, sem corte | sp_max | AE + Classif. − Baseline | -0,37 | 1,23 | 1/5 | [-1,03; +0,34] | 0.680 | 0.326 |
| results | µ = 250 → 300, sem corte | auc | AE + Classif. − Baseline | -0.0054 | 0.0131 | 1/5 | [-0.0104; -0.0004] | 0.573 | 0.037 |
| results | µ = 250 → 300, sem corte | pf_same_pd_tight | AE + Classif. − Baseline | -0,15 | 3,31 | 3/5 | [-1,76; +1,41] | 0.948 | 0.857 |
| results | µ = 250 → 300, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +2,18 | 0,57 | 5/5 | [+1,55; +2,74] | 0.019 | 0.002 |
| results | µ = 250 → 300, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0125 | 0.0016 | 5/5 | [+0.0065; +0.0185] | 0.001 | 0.002 |
| results | µ = 250 → 300, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -4,46 | 1,18 | 0/5 | [-5,78; -3,07] | 0.020 | 0.002 |
| results | µ = 250 → 300, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +5,39 | 1,73 | 5/5 | [+4,64; +6,18] | 0.038 | 0.002 |
| results | µ = 250 → 300, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0441 | 0.0191 | 5/5 | [+0.0368; +0.0516] | 0.105 | 0.002 |
| results | µ = 250 → 300, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -10,57 | 3,32 | 0/5 | [-12,27; -8,90] | 0.027 | 0.002 |
| results | µ = 250 → 300, 2σ | sp_max | DeepNN − Baseline | +4,17 | 1,94 | 5/5 | [+3,46; +4,96] | 0.065 | 0.002 |
| results | µ = 250 → 300, 2σ | auc | DeepNN − Baseline | +0.0348 | 0.0196 | 5/5 | [+0.0282; +0.0414] | 0.115 | 0.002 |
| results | µ = 250 → 300, 2σ | pf_same_pd_tight | DeepNN − Baseline | -8,22 | 3,69 | 0/5 | [-9,84; -6,66] | 0.059 | 0.002 |
| results | µ = 250 → 300, 2σ | sp_max | AE + Classif. − Baseline | +0,56 | 2,96 | 3/5 | [+0,11; +1,07] | 0.792 | 0.011 |
| results | µ = 250 → 300, 2σ | auc | AE + Classif. − Baseline | +0.0060 | 0.0268 | 3/5 | [+0.0022; +0.0096] | 0.755 | 0.002 |
| results | µ = 250 → 300, 2σ | pf_same_pd_tight | AE + Classif. − Baseline | -1,20 | 5,86 | 2/5 | [-2,26; -0,09] | 0.776 | 0.034 |
| results | µ = 250 → 300, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +1,22 | 0,48 | 5/5 | [+0,79; +1,63] | 0.057 | 0.002 |
| results | µ = 250 → 300, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0093 | 0.0042 | 5/5 | [+0.0055; +0.0130] | 0.105 | 0.002 |
| results | µ = 250 → 300, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -2,35 | 0,67 | 0/5 | [-3,20; -1,46] | 0.026 | 0.002 |
| results/grid | µ = 0, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0,79 | 0,26 | 5/5 | [+0,26; +1,23] | 0.033 | 0.012 |
| results/grid | µ = 0, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0061 | 0.0021 | 5/5 | [+0.0013; +0.0114] | 0.034 | 0.068 |
| results/grid | µ = 0, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -0,87 | 0,40 | 0/5 | [-1,87; +0,00] | 0.094 | 0.156 |
| results/grid | µ = 0, sem corte | sp_max | DeepNN − Baseline | +0,40 | 0,19 | 5/5 | [+0,04; +0,72] | 0.073 | 0.036 |
| results/grid | µ = 0, sem corte | auc | DeepNN − Baseline | +0.0034 | 0.0015 | 5/5 | [+0.0000; +0.0069] | 0.052 | 0.096 |
| results/grid | µ = 0, sem corte | pf_same_pd_tight | DeepNN − Baseline | -0,61 | 0,52 | 0/5 | [-1,35; +0,08] | 0.310 | 0.184 |
| results/grid | µ = 0, sem corte | sp_max | AE + Classif. − Baseline | -1,25 | 0,14 | 0/5 | [-1,88; -0,69] | 7.6e-04 | 0.002 |
| results/grid | µ = 0, sem corte | auc | AE + Classif. − Baseline | -0.0054 | 0.0009 | 0/5 | [-0.0099; -0.0007] | 0.003 | 0.081 |
| results/grid | µ = 0, sem corte | pf_same_pd_tight | AE + Classif. − Baseline | +1,81 | 0,28 | 5/5 | [+0,65; +3,07] | 0.002 | 0.008 |
| results/grid | µ = 0, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0,38 | 0,42 | 4/5 | [+0,07; +0,67] | 0.247 | 0.036 |
| results/grid | µ = 0, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0027 | 0.0030 | 4/5 | [-0.0007; +0.0065] | 0.242 | 0.118 |
| results/grid | µ = 0, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -0,26 | 0,53 | 1/5 | [-0,90; +0,23] | 0.515 | 0.317 |
| results/grid | µ = 0, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0,61 | 0,14 | 5/5 | [+0,24; +1,06] | 0.010 | 0.009 |
| results/grid | µ = 0, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0045 | 0.0020 | 5/5 | [+0.0015; +0.0081] | 0.078 | 0.018 |
| results/grid | µ = 0, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -0,66 | 0,45 | 0/5 | [-1,36; -0,11] | 0.272 | 0.060 |
| results/grid | µ = 0, 2σ | sp_max | DeepNN − Baseline | +0,49 | 0,11 | 5/5 | [+0,11; +0,91] | 0.010 | 0.026 |
| results/grid | µ = 0, 2σ | auc | DeepNN − Baseline | +0.0033 | 0.0021 | 5/5 | [+0.0000; +0.0069] | 0.156 | 0.082 |
| results/grid | µ = 0, 2σ | pf_same_pd_tight | DeepNN − Baseline | -0,54 | 0,38 | 0/5 | [-1,14; +0,03] | 0.272 | 0.132 |
| results/grid | µ = 0, 2σ | sp_max | AE + Classif. − Baseline | -0,58 | 0,15 | 0/5 | [-0,99; -0,21] | 0.010 | 0.002 |
| results/grid | µ = 0, 2σ | auc | AE + Classif. − Baseline | -0.0049 | 0.0016 | 0/5 | [-0.0082; -0.0019] | 0.038 | 0.008 |
| results/grid | µ = 0, 2σ | pf_same_pd_tight | AE + Classif. − Baseline | +1,28 | 0,18 | 5/5 | [+0,60; +1,94] | 0.002 | 0.002 |
| results/grid | µ = 0, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0,12 | 0,15 | 4/5 | [-0,12; +0,39] | 0.292 | 0.294 |
| results/grid | µ = 0, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0013 | 0.0013 | 4/5 | [-0.0006; +0.0034] | 0.210 | 0.215 |
| results/grid | µ = 0, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -0,13 | 0,26 | 1/5 | [-0,62; +0,23] | 0.497 | 0.443 |
| results/grid | µ = 250 → 300, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +2,03 | 0,69 | 5/5 | [+1,47; +2,63] | 0.048 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0131 | 0.0031 | 5/5 | [+0.0089; +0.0173] | 0.009 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -4,36 | 1,62 | 0/5 | [-5,46; -2,83] | 0.063 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | sp_max | DeepNN − Baseline | +1,36 | 0,84 | 5/5 | [+0,80; +1,86] | 0.193 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | auc | DeepNN − Baseline | +0.0028 | 0.0020 | 5/5 | [-0.0017; +0.0072] | 0.193 | 0.436 |
| results/grid | µ = 250 → 300, sem corte | pf_same_pd_tight | DeepNN − Baseline | -3,05 | 1,89 | 0/5 | [-3,99; -1,50] | 0.222 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | sp_max | AE + Classif. − Baseline | +0,39 | 0,23 | 4/5 | [-0,18; +0,91] | 0.193 | 0.219 |
| results/grid | µ = 250 → 300, sem corte | auc | AE + Classif. − Baseline | +0.0021 | 0.0034 | 3/5 | [-0.0014; +0.0052] | 0.413 | 0.436 |
| results/grid | µ = 250 → 300, sem corte | pf_same_pd_tight | AE + Classif. − Baseline | -0,58 | 0,65 | 1/5 | [-1,89; +0,67] | 0.325 | 0.341 |
| results/grid | µ = 250 → 300, sem corte | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0,67 | 0,57 | 5/5 | [+0,40; +1,05] | 0.193 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0102 | 0.0021 | 5/5 | [+0.0077; +0.0129] | 0.008 | 0.002 |
| results/grid | µ = 250 → 300, sem corte | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -1,30 | 1,14 | 0/5 | [-2,14; -0,63] | 0.325 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − Baseline | +1,34 | 0,20 | 5/5 | [+0,88; +1,84] | 0.002 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − Baseline | +0.0093 | 0.0030 | 5/5 | [+0.0060; +0.0126] | 0.038 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − Baseline | -2,71 | 0,35 | 0/5 | [-3,67; -1,53] | 0.001 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | sp_max | DeepNN − Baseline | +0,87 | 0,43 | 5/5 | [+0,49; +1,20] | 0.121 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | auc | DeepNN − Baseline | +0.0036 | 0.0046 | 4/5 | [+0.0014; +0.0057] | 0.481 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | pf_same_pd_tight | DeepNN − Baseline | -1,69 | 0,66 | 0/5 | [-2,48; -0,79] | 0.057 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | sp_max | AE + Classif. − Baseline | -0,68 | 0,54 | 1/5 | [-1,25; -0,08] | 0.268 | 0.025 |
| results/grid | µ = 250 → 300, 2σ | auc | AE + Classif. − Baseline | -0.0052 | 0.0056 | 1/5 | [-0.0089; -0.0016] | 0.481 | 0.005 |
| results/grid | µ = 250 → 300, 2σ | pf_same_pd_tight | AE + Classif. − Baseline | +1,37 | 1,05 | 4/5 | [+0,15; +2,68] | 0.248 | 0.046 |
| results/grid | µ = 250 → 300, 2σ | sp_max | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0,48 | 0,48 | 5/5 | [+0,18; +0,87] | 0.268 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | auc | DeepNN + Regul. (BN + dropout + L2) − DeepNN | +0.0057 | 0.0048 | 4/5 | [+0.0035; +0.0079] | 0.444 | 0.002 |
| results/grid | µ = 250 → 300, 2σ | pf_same_pd_tight | DeepNN + Regul. (BN + dropout + L2) − DeepNN | -1,03 | 0,95 | 0/5 | [-1,76; -0,11] | 0.248 | 0.046 |

Razão EP do teste (bootstrap) / EP do treino (± folds / √5), SP máximo: mediana 4.2, faixa 0.7–15.3 (32 casos).
