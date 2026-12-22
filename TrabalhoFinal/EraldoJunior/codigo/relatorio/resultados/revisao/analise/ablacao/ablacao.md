# Ablação: profundidade, BatchNorm, dropout, L2 e z-score (revisão, item 1)

Treino do artigo (lr 1e-3, lote 1024), validação cruzada 3 × 5 (15 modelos por variante, mesmos folds e sementes para todas), teste de sempre. ± = desvio entre os 15 modelos; IC 95 % = bootstrap por evento (B = 2000); p t = t pareado corrigido (J = 15, ρ = 1/4); Holm dentro de cada família.

## µ = 0, sem corte

| Variante | Parâmetros | SP máx val | SP máx teste ± (folds) | IC 95 % | AUC | P_F Tight (limiar da validação) |
|---|---|---|---|---|---|---|
| Baseline | 511 | 93,99 ± 0,52 | 94,09 ± 0,35 | [93,08; 95,21] | 0.9686 | 6,39 ± 0,48 |
| Baseline + BN | 521 | 95,01 ± 0,40 | 95,31 ± 0,33 | [94,48; 96,24] | 0.9747 | 5,14 ± 0,54 |
| Baseline + BN + dropout + L2 | 521 | 94,91 ± 0,43 | 95,22 ± 0,34 | [94,36; 96,13] | 0.9733 | 5,20 ± 0,50 |
| Baseline, entrada z-score | 511 | 94,91 ± 0,54 | 94,84 ± 0,29 | [93,97; 95,79] | 0.9724 | 5,12 ± 0,25 |
| DeepNN | 23297 | 95,22 ± 0,40 | 95,32 ± 0,13 | [94,48; 96,26] | 0.9750 | 4,89 ± 0,16 |
| DeepNN + BN | 23745 | 95,93 ± 0,33 | 95,89 ± 0,23 | [95,06; 96,76] | 0.9787 | 4,50 ± 0,38 |
| DeepNN + dropout | 23297 | 95,72 ± 0,30 | 95,80 ± 0,17 | [94,96; 96,71] | 0.9785 | 4,37 ± 0,33 |
| DeepNN + L2 | 23297 | 95,52 ± 0,36 | 95,37 ± 0,22 | [94,51; 96,34] | 0.9762 | 4,59 ± 0,40 |
| DeepNN + BN + dropout | 23745 | 96,01 ± 0,30 | 95,86 ± 0,16 | [95,05; 96,77] | 0.9799 | 4,15 ± 0,25 |
| DeepNN + BN + L2 | 23745 | 95,93 ± 0,31 | 95,97 ± 0,16 | [95,13; 96,83] | 0.9788 | 4,35 ± 0,26 |
| DeepNN + dropout + L2 | 23297 | 95,75 ± 0,36 | 95,75 ± 0,19 | [94,94; 96,70] | 0.9794 | 3,97 ± 0,30 |
| DeepNN + Regul. (BN + dropout + L2) | 23745 | 96,01 ± 0,30 | 95,88 ± 0,18 | [95,07; 96,78] | 0.9799 | 4,14 ± 0,26 |
| DeepNN, entrada z-score | 23297 | 95,77 ± 0,48 | 95,43 ± 0,23 | [94,56; 96,36] | 0.9734 | 4,91 ± 0,55 |
| AE + Classif. | 8969 | 92,69 ± 1,48 | 93,37 ± 1,15 | [92,41; 94,55] | 0.9620 | 7,61 ± 1,78 |

Contrastes no SP máximo de teste:

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Lacuna do artigo: DeepNN + Regul. − Baseline | +1,79 | 0,36 | 15/15 | [+1,15; +2,42] | 4.9e-07 | 5.0e-04 |
| Caminho A, 1. normalização: Baseline + BN − Baseline | +1,22 | 0,53 | 15/15 | [+0,67; +1,78] | 0.003 | 0.002 | (68 % da lacuna)
| Caminho A, 2. profundidade com BN: DeepNN + BN − Baseline + BN | +0,58 | 0,35 | 15/15 | [+0,18; +0,96] | 0.021 | 0.004 | (33 % da lacuna)
| Caminho A, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | -0,02 | 0,25 | 7/15 | [-0,13; +0,13] | 0.895 | 0.962 | (-1 % da lacuna)
| Caminho B, 1. profundidade sem BN: DeepNN − Baseline | +1,23 | 0,40 | 15/15 | [+0,72; +1,77] | 2.4e-04 | 0.002 | (69 % da lacuna)
| Caminho B, 2. normalização na DeepNN: DeepNN + BN − DeepNN | +0,58 | 0,23 | 15/15 | [+0,18; +0,95] | 9.5e-04 | 0.012 | (32 % da lacuna)
| Caminho B, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | -0,02 | 0,25 | 7/15 | [-0,13; +0,13] | 0.895 | 0.962 | (-1 % da lacuna)
| Mesma regularização, rasa × profunda: DeepNN + Regul. − Baseline + BN + dropout + L2 | +0,66 | 0,38 | 14/15 | [+0,24; +1,12] | 0.038 | 0.005 |
| z-score na rasa: Baseline z-score − Baseline | +0,76 | 0,50 | 13/15 | [+0,17; +1,38] | 0.069 | 0.021 |
| BN × z-score na rasa: Baseline + BN − Baseline z-score | +0,47 | 0,39 | 14/15 | [+0,12; +0,82] | 0.104 | 0.021 |
| z-score na profunda: DeepNN z-score − DeepNN | +0,11 | 0,26 | 10/15 | [-0,30; +0,49] | 0.472 | 0.647 |
| BN × z-score na profunda: DeepNN + BN − DeepNN z-score | +0,47 | 0,34 | 14/15 | [+0,15; +0,78] | 0.082 | 0.012 |

Fatorial 2³ na DeepNN (efeito = média com o fator − média sem, sobre as 4 combinações dos outros dois; interação = metade da diferença entre o efeito de um fator com e sem o outro):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| efeito principal: BatchNorm | +0,34 | 0,16 | 15/15 | [+0,08; +0,57] | 0.013 | 0.024 |
| efeito principal: dropout 0,3 | +0,19 | 0,12 | 14/15 | [+0,07; +0,30] | 0.059 | 0.005 |
| efeito principal: L2 1e-4 | +0,02 | 0,14 | 9/15 | [-0,08; +0,13] | 1.000 | 1.000 |
| interação: BatchNorm × dropout 0,3 | -0,25 | 0,15 | 0/15 | [-0,35; -0,11] | 0.059 | 0.003 |
| interação: BatchNorm × L2 1e-4 | +0,02 | 0,10 | 11/15 | [-0,09; +0,11] | 1.000 | 1.000 |
| interação: dropout 0,3 × L2 1e-4 | -0,04 | 0,12 | 6/15 | [-0,11; +0,05] | 1.000 | 1.000 |

## µ = 0, 2σ

| Variante | Parâmetros | SP máx val | SP máx teste ± (folds) | IC 95 % | AUC | P_F Tight (limiar da validação) |
|---|---|---|---|---|---|---|
| Baseline | 511 | 93,38 ± 0,56 | 93,46 ± 0,70 | [92,45; 94,56] | 0.9646 | 8,05 ± 0,86 |
| Baseline + BN | 521 | 95,63 ± 0,37 | 95,80 ± 0,24 | [94,98; 96,72] | 0.9803 | 4,24 ± 0,35 |
| Baseline + BN + dropout + L2 | 521 | 95,57 ± 0,42 | 95,67 ± 0,18 | [94,85; 96,64] | 0.9785 | 4,44 ± 0,41 |
| Baseline, entrada z-score | 511 | 95,45 ± 0,53 | 95,68 ± 0,26 | [94,85; 96,62] | 0.9796 | 4,48 ± 0,29 |
| DeepNN | 23297 | 96,18 ± 0,38 | 96,27 ± 0,12 | [95,46; 97,14] | 0.9833 | 3,64 ± 0,18 |
| DeepNN + BN | 23745 | 96,73 ± 0,38 | 96,63 ± 0,17 | [95,86; 97,45] | 0.9843 | 3,49 ± 0,40 |
| DeepNN + dropout | 23297 | 96,65 ± 0,36 | 96,66 ± 0,15 | [95,87; 97,50] | 0.9851 | 3,24 ± 0,15 |
| DeepNN + L2 | 23297 | 96,35 ± 0,38 | 96,31 ± 0,15 | [95,51; 97,19] | 0.9814 | 3,95 ± 0,25 |
| DeepNN + BN + dropout | 23745 | 96,71 ± 0,36 | 96,69 ± 0,10 | [95,94; 97,52] | 0.9852 | 3,38 ± 0,23 |
| DeepNN + BN + L2 | 23745 | 96,76 ± 0,36 | 96,70 ± 0,13 | [95,95; 97,52] | 0.9845 | 3,44 ± 0,37 |
| DeepNN + dropout + L2 | 23297 | 96,56 ± 0,36 | 96,45 ± 0,10 | [95,71; 97,32] | 0.9837 | 3,57 ± 0,17 |
| DeepNN + Regul. (BN + dropout + L2) | 23745 | 96,74 ± 0,36 | 96,68 ± 0,13 | [95,94; 97,51] | 0.9855 | 3,35 ± 0,23 |
| DeepNN, entrada z-score | 23297 | 96,43 ± 0,34 | 96,48 ± 0,18 | [95,71; 97,35] | 0.9810 | 3,71 ± 0,38 |
| AE + Classif. | 8969 | 93,10 ± 1,65 | 93,54 ± 1,58 | [92,53; 94,65] | 0.9639 | 7,52 ± 2,04 |

Contrastes no SP máximo de teste:

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Lacuna do artigo: DeepNN + Regul. − Baseline | +3,22 | 0,68 | 15/15 | [+2,44; +4,00] | 7.0e-07 | 5.0e-04 |
| Caminho A, 1. normalização: Baseline + BN − Baseline | +2,34 | 0,76 | 15/15 | [+1,72; +3,02] | 2.5e-04 | 0.002 | (73 % da lacuna)
| Caminho A, 2. profundidade com BN: DeepNN + BN − Baseline + BN | +0,83 | 0,29 | 15/15 | [+0,36; +1,25] | 2.9e-04 | 0.002 | (26 % da lacuna)
| Caminho A, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | +0,05 | 0,22 | 8/15 | [-0,09; +0,20] | 0.703 | 0.468 | (1 % da lacuna)
| Caminho B, 1. profundidade sem BN: DeepNN − Baseline | +2,82 | 0,71 | 15/15 | [+2,08; +3,53] | 1.7e-05 | 0.002 | (87 % da lacuna)
| Caminho B, 2. normalização na DeepNN: DeepNN + BN − DeepNN | +0,36 | 0,23 | 14/15 | [+0,04; +0,70] | 0.029 | 0.062 | (11 % da lacuna)
| Caminho B, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | +0,05 | 0,22 | 8/15 | [-0,09; +0,20] | 0.703 | 0.468 | (1 % da lacuna)
| Mesma regularização, rasa × profunda: DeepNN + Regul. − Baseline + BN + dropout + L2 | +1,01 | 0,22 | 15/15 | [+0,51; +1,49] | 4.9e-06 | 0.003 |
| z-score na rasa: Baseline z-score − Baseline | +2,22 | 0,73 | 15/15 | [+1,55; +2,91] | 3.5e-04 | 0.003 |
| BN × z-score na rasa: Baseline + BN − Baseline z-score | +0,12 | 0,30 | 11/15 | [-0,25; +0,49] | 0.642 | 0.762 |
| z-score na profunda: DeepNN z-score − DeepNN | +0,21 | 0,24 | 12/15 | [-0,17; +0,59] | 0.426 | 0.762 |
| BN × z-score na profunda: DeepNN + BN − DeepNN z-score | +0,15 | 0,26 | 10/15 | [-0,14; +0,44] | 0.642 | 0.762 |

Fatorial 2³ na DeepNN (efeito = média com o fator − média sem, sobre as 4 combinações dos outros dois; interação = metade da diferença entre o efeito de um fator com e sem o outro):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| efeito principal: BatchNorm | +0,25 | 0,08 | 15/15 | [+0,04; +0,44] | 6.9e-04 | 0.125 |
| efeito principal: dropout 0,3 | +0,14 | 0,11 | 13/15 | [+0,05; +0,27] | 0.171 | 0.003 |
| efeito principal: L2 1e-4 | -0,03 | 0,09 | 6/15 | [-0,13; +0,09] | 0.769 | 0.743 |
| interação: BatchNorm × dropout 0,3 | -0,12 | 0,07 | 1/15 | [-0,24; -0,02] | 0.029 | 0.125 |
| interação: BatchNorm × L2 1e-4 | +0,06 | 0,11 | 11/15 | [-0,04; +0,14] | 0.769 | 0.552 |
| interação: dropout 0,3 × L2 1e-4 | -0,08 | 0,07 | 1/15 | [-0,14; -0,01] | 0.191 | 0.125 |

## µ = 250 → 300, sem corte

| Variante | Parâmetros | SP máx val | SP máx teste ± (folds) | IC 95 % | AUC | P_F Tight (limiar da validação) |
|---|---|---|---|---|---|---|
| Baseline | 511 | 85,56 ± 1,06 | 83,04 ± 0,97 | [81,98; 84,39] | 0.9062 | 19,77 ± 1,77 |
| Baseline + BN | 521 | 87,81 ± 0,93 | 84,61 ± 0,13 | [83,59; 85,94] | 0.9190 | 16,53 ± 1,00 |
| Baseline + BN + dropout + L2 | 521 | 87,78 ± 1,00 | 84,54 ± 0,17 | [83,54; 85,88] | 0.9189 | 16,39 ± 0,96 |
| Baseline, entrada z-score | 511 | 86,76 ± 0,87 | 84,23 ± 0,28 | [83,22; 85,48] | 0.9101 | 18,03 ± 0,98 |
| DeepNN | 23297 | 87,91 ± 1,03 | 84,86 ± 0,39 | [83,82; 86,15] | 0.9199 | 16,12 ± 0,89 |
| DeepNN + BN | 23745 | 88,80 ± 0,71 | 86,48 ± 0,42 | [85,51; 87,63] | 0.9266 | 14,30 ± 0,90 |
| DeepNN + dropout | 23297 | 88,28 ± 0,99 | 85,46 ± 0,58 | [84,42; 86,78] | 0.9241 | 15,12 ± 1,30 |
| DeepNN + L2 | 23297 | 88,20 ± 0,92 | 85,11 ± 0,39 | [84,06; 86,41] | 0.9221 | 15,40 ± 1,03 |
| DeepNN + BN + dropout | 23745 | 89,31 ± 0,75 | 86,69 ± 0,25 | [85,74; 87,95] | 0.9318 | 13,58 ± 0,87 |
| DeepNN + BN + L2 | 23745 | 88,75 ± 0,74 | 86,47 ± 0,46 | [85,52; 87,65] | 0.9246 | 14,47 ± 1,05 |
| DeepNN + dropout + L2 | 23297 | 88,51 ± 0,99 | 85,84 ± 0,58 | [84,80; 87,09] | 0.9267 | 14,60 ± 1,24 |
| DeepNN + Regul. (BN + dropout + L2) | 23745 | 89,40 ± 0,80 | 86,94 ± 0,31 | [85,96; 88,17] | 0.9325 | 13,32 ± 0,95 |
| DeepNN, entrada z-score | 23297 | 87,31 ± 0,74 | 84,62 ± 0,36 | [83,62; 85,86] | 0.9112 | 17,43 ± 0,96 |
| AE + Classif. | 8969 | 84,82 ± 1,05 | 82,60 ± 0,73 | [81,59; 83,93] | 0.8988 | 21,01 ± 1,39 |

Contrastes no SP máximo de teste:

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Lacuna do artigo: DeepNN + Regul. − Baseline | +3,90 | 0,98 | 15/15 | [+3,09; +4,65] | 5.5e-06 | 5.0e-04 |
| Caminho A, 1. normalização: Baseline + BN − Baseline | +1,57 | 1,01 | 15/15 | [+0,95; +2,20] | 0.031 | 0.002 | (40 % da lacuna)
| Caminho A, 2. profundidade com BN: DeepNN + BN − Baseline + BN | +1,87 | 0,40 | 15/15 | [+1,28; +2,41] | 2.8e-06 | 0.002 | (48 % da lacuna)
| Caminho A, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | +0,46 | 0,45 | 13/15 | [+0,23; +0,71] | 0.090 | 0.002 | (12 % da lacuna)
| Caminho B, 1. profundidade sem BN: DeepNN − Baseline | +1,82 | 1,21 | 15/15 | [+1,13; +2,50] | 0.037 | 0.002 | (47 % da lacuna)
| Caminho B, 2. normalização na DeepNN: DeepNN + BN − DeepNN | +1,62 | 0,47 | 15/15 | [+1,07; +2,13] | 8.4e-05 | 0.002 | (42 % da lacuna)
| Caminho B, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | +0,46 | 0,45 | 13/15 | [+0,23; +0,71] | 0.090 | 0.002 | (12 % da lacuna)
| Mesma regularização, rasa × profunda: DeepNN + Regul. − Baseline + BN + dropout + L2 | +2,40 | 0,28 | 15/15 | [+1,78; +2,92] | 1.9e-09 | 0.003 |
| z-score na rasa: Baseline z-score − Baseline | +1,19 | 1,04 | 14/15 | [+0,57; +1,79] | 0.146 | 0.003 |
| BN × z-score na rasa: Baseline + BN − Baseline z-score | +0,38 | 0,31 | 13/15 | [+0,02; +0,82] | 0.146 | 0.088 |
| z-score na profunda: DeepNN z-score − DeepNN | -0,24 | 0,41 | 4/15 | [-0,70; +0,18] | 0.321 | 0.248 |
| BN × z-score na profunda: DeepNN + BN − DeepNN z-score | +1,86 | 0,44 | 15/15 | [+1,36; +2,34] | 1.1e-05 | 0.003 |

Fatorial 2³ na DeepNN (efeito = média com o fator − média sem, sobre as 4 combinações dos outros dois; interação = metade da diferença entre o efeito de um fator com e sem o outro):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| efeito principal: BatchNorm | +1,33 | 0,46 | 15/15 | [+0,87; +1,74] | 9.0e-04 | 0.003 |
| efeito principal: dropout 0,3 | +0,50 | 0,23 | 15/15 | [+0,36; +0,67] | 0.007 | 0.003 |
| efeito principal: L2 1e-4 | +0,22 | 0,30 | 12/15 | [+0,11; +0,31] | 0.875 | 0.003 |
| interação: BatchNorm × dropout 0,3 | -0,16 | 0,30 | 4/15 | [-0,31; +0,01] | 1.000 | 0.096 |
| interação: BatchNorm × L2 1e-4 | -0,10 | 0,23 | 6/15 | [-0,20; -0,00] | 1.000 | 0.096 |
| interação: dropout 0,3 × L2 1e-4 | +0,09 | 0,17 | 11/15 | [+0,02; +0,16] | 1.000 | 0.045 |

## µ = 250 → 300, 2σ

| Variante | Parâmetros | SP máx val | SP máx teste ± (folds) | IC 95 % | AUC | P_F Tight (limiar da validação) |
|---|---|---|---|---|---|---|
| Baseline | 511 | 85,61 ± 1,44 | 83,45 ± 1,27 | [82,45; 84,80] | 0.9049 | 17,79 ± 1,71 |
| Baseline + BN | 521 | 88,97 ± 0,83 | 86,30 ± 0,35 | [85,33; 87,55] | 0.9310 | 12,15 ± 0,87 |
| Baseline + BN + dropout + L2 | 521 | 88,81 ± 0,87 | 86,07 ± 0,23 | [85,08; 87,35] | 0.9298 | 12,44 ± 1,01 |
| Baseline, entrada z-score | 511 | 88,50 ± 0,99 | 86,35 ± 0,50 | [85,38; 87,54] | 0.9289 | 13,09 ± 0,98 |
| DeepNN | 23297 | 89,23 ± 0,81 | 86,79 ± 0,39 | [85,78; 88,01] | 0.9325 | 12,17 ± 0,80 |
| DeepNN + BN | 23745 | 89,68 ± 0,76 | 87,50 ± 0,41 | [86,57; 88,65] | 0.9350 | 12,32 ± 0,80 |
| DeepNN + dropout | 23297 | 89,62 ± 0,88 | 87,15 ± 0,27 | [86,18; 88,36] | 0.9366 | 11,70 ± 0,87 |
| DeepNN + L2 | 23297 | 89,43 ± 0,93 | 86,99 ± 0,18 | [86,00; 88,23] | 0.9333 | 12,18 ± 0,74 |
| DeepNN + BN + dropout | 23745 | 90,00 ± 0,84 | 87,74 ± 0,24 | [86,79; 88,91] | 0.9411 | 11,04 ± 0,76 |
| DeepNN + BN + L2 | 23745 | 89,65 ± 0,78 | 87,61 ± 0,26 | [86,68; 88,74] | 0.9348 | 12,19 ± 1,00 |
| DeepNN + dropout + L2 | 23297 | 89,65 ± 0,81 | 87,10 ± 0,33 | [86,10; 88,31] | 0.9361 | 12,04 ± 0,80 |
| DeepNN + Regul. (BN + dropout + L2) | 23745 | 90,06 ± 0,86 | 87,77 ± 0,33 | [86,81; 88,92] | 0.9409 | 11,22 ± 0,63 |
| DeepNN, entrada z-score | 23297 | 88,97 ± 0,84 | 86,89 ± 0,37 | [85,94; 88,07] | 0.9321 | 12,84 ± 0,86 |
| AE + Classif. | 8969 | 85,28 ± 1,27 | 83,25 ± 0,87 | [82,24; 84,62] | 0.9041 | 19,11 ± 1,47 |

Contrastes no SP máximo de teste:

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Lacuna do artigo: DeepNN + Regul. − Baseline | +4,32 | 1,43 | 15/15 | [+3,60; +5,06] | 1.0e-04 | 5.0e-04 |
| Caminho A, 1. normalização: Baseline + BN − Baseline | +2,85 | 1,15 | 15/15 | [+2,13; +3,56] | 0.002 | 0.002 | (66 % da lacuna)
| Caminho A, 2. profundidade com BN: DeepNN + BN − Baseline + BN | +1,20 | 0,64 | 14/15 | [+0,64; +1,73] | 0.010 | 0.002 | (28 % da lacuna)
| Caminho A, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | +0,27 | 0,61 | 12/15 | [+0,01; +0,53] | 0.438 | 0.039 | (6 % da lacuna)
| Caminho B, 1. profundidade sem BN: DeepNN − Baseline | +3,34 | 1,21 | 15/15 | [+2,64; +4,03] | 7.2e-04 | 0.002 | (77 % da lacuna)
| Caminho B, 2. normalização na DeepNN: DeepNN + BN − DeepNN | +0,71 | 0,68 | 12/15 | [+0,24; +1,20] | 0.168 | 0.008 | (16 % da lacuna)
| Caminho B, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN | +0,27 | 0,61 | 12/15 | [+0,01; +0,53] | 0.438 | 0.039 | (6 % da lacuna)
| Mesma regularização, rasa × profunda: DeepNN + Regul. − Baseline + BN + dropout + L2 | +1,70 | 0,43 | 15/15 | [+1,19; +2,18] | 3.0e-05 | 0.003 |
| z-score na rasa: Baseline z-score − Baseline | +2,89 | 1,47 | 15/15 | [+2,23; +3,53] | 0.014 | 0.003 |
| BN × z-score na rasa: Baseline + BN − Baseline z-score | -0,04 | 0,54 | 8/15 | [-0,40; +0,34] | 1.000 | 1.000 |
| z-score na profunda: DeepNN z-score − DeepNN | +0,10 | 0,50 | 10/15 | [-0,35; +0,58] | 1.000 | 1.000 |
| BN × z-score na profunda: DeepNN + BN − DeepNN z-score | +0,61 | 0,60 | 12/15 | [+0,15; +1,07] | 0.276 | 0.024 |

Fatorial 2³ na DeepNN (efeito = média com o fator − média sem, sobre as 4 combinações dos outros dois; interação = metade da diferença entre o efeito de um fator com e sem o outro):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| efeito principal: BatchNorm | +0,65 | 0,29 | 15/15 | [+0,30; +0,99] | 0.008 | 0.003 |
| efeito principal: dropout 0,3 | +0,22 | 0,28 | 13/15 | [+0,09; +0,37] | 0.907 | 0.010 |
| efeito principal: L2 1e-4 | +0,07 | 0,16 | 10/15 | [-0,02; +0,14] | 1.000 | 0.456 |
| interação: BatchNorm × dropout 0,3 | -0,02 | 0,28 | 9/15 | [-0,17; +0,14] | 1.000 | 1.000 |
| interação: BatchNorm × L2 1e-4 | -0,00 | 0,17 | 8/15 | [-0,09; +0,08] | 1.000 | 1.000 |
| interação: dropout 0,3 × L2 1e-4 | -0,08 | 0,13 | 3/15 | [-0,16; -0,03] | 1.000 | 0.020 |

## Efeito do corte 2σ por variante (2σ − sem corte, SP máximo de teste)

Mesmos clusters e eventos nas duas condições de cada µ; pareado por modelo (mesmo fold e semente).

| µ | Variante | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|---|
| µ = 0 | Baseline | -0,63 | 0,68 | 3/15 | [-1,18; -0,14] | 0.238 | 0.020 |
| µ = 0 | Baseline + BN | +0,49 | 0,34 | 15/15 | [+0,05; +0,96] | 0.091 | 0.096 |
| µ = 0 | Baseline + BN + dropout + L2 | +0,46 | 0,38 | 15/15 | [+0,04; +0,95] | 0.157 | 0.096 |
| µ = 0 | Baseline, entrada z-score | +0,83 | 0,39 | 14/15 | [+0,32; +1,38] | 0.009 | 0.010 |
| µ = 0 | DeepNN | +0,96 | 0,15 | 15/15 | [+0,44; +1,46] | 2.5e-07 | 0.007 |
| µ = 0 | DeepNN + BN | +0,74 | 0,29 | 15/15 | [+0,35; +1,17] | 0.003 | 0.007 |
| µ = 0 | DeepNN + dropout | +0,86 | 0,24 | 15/15 | [+0,45; +1,36] | 1.6e-04 | 0.007 |
| µ = 0 | DeepNN + L2 | +0,94 | 0,30 | 15/15 | [+0,44; +1,44] | 5.3e-04 | 0.007 |
| µ = 0 | DeepNN + BN + dropout | +0,82 | 0,21 | 15/15 | [+0,39; +1,27] | 7.5e-05 | 0.007 |
| µ = 0 | DeepNN + BN + L2 | +0,73 | 0,24 | 15/15 | [+0,34; +1,20] | 7.1e-04 | 0.007 |
| µ = 0 | DeepNN + dropout + L2 | +0,70 | 0,21 | 15/15 | [+0,30; +1,21] | 3.6e-04 | 0.007 |
| µ = 0 | DeepNN + Regul. (BN + dropout + L2) | +0,80 | 0,22 | 15/15 | [+0,38; +1,25] | 1.6e-04 | 0.007 |
| µ = 0 | DeepNN, entrada z-score | +1,05 | 0,26 | 15/15 | [+0,59; +1,54] | 6.4e-05 | 0.007 |
| µ = 0 | AE + Classif. | +0,16 | 2,04 | 9/15 | [-0,54; +0,79] | 0.890 | 0.662 |
| µ = 250 → 300 | Baseline | +0,41 | 1,29 | 12/15 | [-0,28; +1,06] | 0.644 | 0.253 |
| µ = 250 → 300 | Baseline + BN | +1,70 | 0,38 | 15/15 | [+1,10; +2,27] | 1.7e-05 | 0.007 |
| µ = 250 → 300 | Baseline + BN + dropout + L2 | +1,53 | 0,29 | 15/15 | [+0,96; +2,08] | 3.3e-06 | 0.007 |
| µ = 250 → 300 | Baseline, entrada z-score | +2,12 | 0,64 | 15/15 | [+1,44; +2,74] | 3.0e-04 | 0.007 |
| µ = 250 → 300 | DeepNN | +1,93 | 0,56 | 15/15 | [+1,35; +2,47] | 2.3e-04 | 0.007 |
| µ = 250 → 300 | DeepNN + BN | +1,02 | 0,52 | 14/15 | [+0,58; +1,49] | 0.011 | 0.007 |
| µ = 250 → 300 | DeepNN + dropout | +1,69 | 0,67 | 15/15 | [+1,14; +2,21] | 0.003 | 0.007 |
| µ = 250 → 300 | DeepNN + L2 | +1,88 | 0,36 | 15/15 | [+1,30; +2,42] | 3.2e-06 | 0.007 |
| µ = 250 → 300 | DeepNN + BN + dropout | +1,04 | 0,23 | 15/15 | [+0,56; +1,54] | 1.5e-05 | 0.007 |
| µ = 250 → 300 | DeepNN + BN + L2 | +1,13 | 0,39 | 15/15 | [+0,71; +1,58] | 0.001 | 0.007 |
| µ = 250 → 300 | DeepNN + dropout + L2 | +1,27 | 0,60 | 15/15 | [+0,75; +1,73] | 0.008 | 0.007 |
| µ = 250 → 300 | DeepNN + Regul. (BN + dropout + L2) | +0,83 | 0,34 | 15/15 | [+0,34; +1,31] | 0.003 | 0.007 |
| µ = 250 → 300 | DeepNN, entrada z-score | +2,27 | 0,52 | 15/15 | [+1,70; +2,90] | 2.2e-05 | 0.007 |
| µ = 250 → 300 | AE + Classif. | +0,65 | 1,13 | 11/15 | [+0,29; +1,04] | 0.644 | 0.007 |
