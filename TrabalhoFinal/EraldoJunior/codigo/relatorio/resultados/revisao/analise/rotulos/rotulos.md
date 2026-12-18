# Poucos rótulos: o pré-treino do AE ajuda quando faltam rótulos? (revisão, item 6)

O classificador vê 1 %, 10 % ou 100 % dos rótulos do fold de treino; o AE é pré-treinado no fold inteiro, sem rótulos. Validação e teste completos. 3 × 5 folds × 3 inicializações.

## µ = 0, sem corte

| Modelo | 1 % dos rótulos (~74) | 10 % dos rótulos (~743) | 100 % dos rótulos (~todos) |
|---|---|---|---|
| Baseline | 93,25 ± 1,33 | 93,87 ± 0,32 | 94,09 ± 0,35 |
| DeepNN + Regul. (BN + dropout + L2) | 92,99 ± 0,59 | 94,91 ± 0,33 | 95,88 ± 0,18 |
| AE + Classif. | 89,68 ± 2,72 | 91,05 ± 1,84 | 93,37 ± 1,15 |
| AE + Classif., ajuste fino | 93,70 ± 0,52 | 94,78 ± 0,12 | 95,36 ± 0,13 |

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| 1 %: AE + Classif. − Baseline | -3,57 | 2,88 | 2/15 | [-4,06; -2,96] | 0.180 | 0.006 |
| 1 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -3,31 | 2,53 | 1/15 | [-3,77; -2,81] | 0.178 | 0.006 |
| 1 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | +0,72 | 0,67 | 14/15 | [+0,35; +1,03] | 0.230 | 0.006 |
| 1 %: AE + Classif., ajuste fino − AE + Classif. | +4,02 | 2,53 | 14/15 | [+3,43; +4,53] | 0.093 | 0.006 |
| 10 %: AE + Classif. − Baseline | -2,82 | 1,94 | 0/15 | [-3,44; -2,23] | 0.129 | 0.006 |
| 10 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -3,86 | 1,73 | 0/15 | [-4,60; -3,08] | 0.015 | 0.006 |
| 10 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,13 | 0,36 | 6/15 | [-0,50; +0,23] | 0.695 | 0.522 |
| 10 %: AE + Classif., ajuste fino − AE + Classif. | +3,73 | 1,85 | 15/15 | [+3,01; +4,44] | 0.027 | 0.006 |
| 100 %: AE + Classif. − Baseline | -0,71 | 1,30 | 4/15 | [-1,18; -0,17] | 0.695 | 0.015 |
| 100 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -2,50 | 1,20 | 0/15 | [-3,24; -1,72] | 0.023 | 0.006 |
| 100 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,51 | 0,22 | 1/15 | [-0,85; -0,16] | 0.012 | 0.015 |
| 100 %: AE + Classif., ajuste fino − AE + Classif. | +1,99 | 1,17 | 15/15 | [+1,34; +2,64] | 0.073 | 0.006 |

## µ = 0, 2σ

| Modelo | 1 % dos rótulos (~74) | 10 % dos rótulos (~743) | 100 % dos rótulos (~todos) |
|---|---|---|---|
| Baseline | 92,16 ± 1,28 | 92,75 ± 0,44 | 93,46 ± 0,70 |
| DeepNN + Regul. (BN + dropout + L2) | 93,83 ± 0,87 | 95,75 ± 0,24 | 96,68 ± 0,13 |
| AE + Classif. | 89,67 ± 1,96 | 91,16 ± 1,51 | 93,54 ± 1,58 |
| AE + Classif., ajuste fino | 93,80 ± 0,86 | 95,66 ± 0,27 | 96,33 ± 0,17 |

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| 1 %: AE + Classif. − Baseline | -2,49 | 1,94 | 1/15 | [-2,91; -1,98] | 0.196 | 0.006 |
| 1 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -4,16 | 2,27 | 0/15 | [-4,77; -3,48] | 0.046 | 0.006 |
| 1 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,03 | 1,37 | 9/15 | [-0,31; +0,23] | 1.000 | 1.000 |
| 1 %: AE + Classif., ajuste fino − AE + Classif. | +4,12 | 1,80 | 15/15 | [+3,41; +4,73] | 0.011 | 0.006 |
| 10 %: AE + Classif. − Baseline | -1,59 | 1,59 | 1/15 | [-2,05; -1,09] | 0.391 | 0.006 |
| 10 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -4,59 | 1,42 | 0/15 | [-5,26; -3,77] | 6.1e-04 | 0.006 |
| 10 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,08 | 0,34 | 5/15 | [-0,34; +0,15] | 1.000 | 1.000 |
| 10 %: AE + Classif., ajuste fino − AE + Classif. | +4,50 | 1,60 | 15/15 | [+3,66; +5,17] | 0.002 | 0.006 |
| 100 %: AE + Classif. − Baseline | +0,08 | 1,86 | 10/15 | [-0,27; +0,48] | 1.000 | 1.000 |
| 100 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -3,14 | 1,58 | 0/15 | [-3,89; -2,36] | 0.030 | 0.006 |
| 100 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,34 | 0,23 | 0/15 | [-0,65; -0,07] | 0.104 | 0.064 |
| 100 %: AE + Classif., ajuste fino − AE + Classif. | +2,80 | 1,65 | 15/15 | [+2,08; +3,49] | 0.064 | 0.006 |

## µ = 250 → 300, sem corte

| Modelo | 1 % dos rótulos (~60) | 10 % dos rótulos (~594) | 100 % dos rótulos (~todos) |
|---|---|---|---|
| Baseline | 81,53 ± 1,07 | 81,75 ± 0,67 | 83,04 ± 0,97 |
| DeepNN + Regul. (BN + dropout + L2) | 82,27 ± 1,10 | 84,72 ± 0,39 | 86,94 ± 0,31 |
| AE + Classif. | 81,97 ± 0,64 | 82,16 ± 0,53 | 82,60 ± 0,73 |
| AE + Classif., ajuste fino | 82,42 ± 0,95 | 83,81 ± 0,32 | 84,64 ± 0,24 |

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| 1 %: AE + Classif. − Baseline | +0,43 | 1,29 | 12/15 | [-0,08; +0,94] | 1.000 | 0.470 |
| 1 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -0,30 | 1,27 | 5/15 | [-0,61; +0,03] | 1.000 | 0.470 |
| 1 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | +0,16 | 1,07 | 6/15 | [-0,14; +0,47] | 1.000 | 0.531 |
| 1 %: AE + Classif., ajuste fino − AE + Classif. | +0,46 | 1,01 | 10/15 | [+0,07; +0,83] | 1.000 | 0.126 |
| 10 %: AE + Classif. − Baseline | +0,41 | 1,02 | 11/15 | [-0,26; +1,02] | 1.000 | 0.531 |
| 10 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -2,57 | 0,73 | 0/15 | [-3,12; -2,03] | 2.1e-04 | 0.006 |
| 10 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,92 | 0,48 | 0/15 | [-1,22; -0,59] | 0.033 | 0.006 |
| 10 %: AE + Classif., ajuste fino − AE + Classif. | +1,65 | 0,53 | 15/15 | [+1,05; +2,28] | 6.8e-04 | 0.006 |
| 100 %: AE + Classif. − Baseline | -0,44 | 1,17 | 4/15 | [-1,10; +0,21] | 1.000 | 0.531 |
| 100 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -4,34 | 0,71 | 0/15 | [-5,12; -3,57] | 4.0e-07 | 0.006 |
| 100 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -2,30 | 0,36 | 0/15 | [-2,81; -1,70] | 2.3e-07 | 0.006 |
| 100 %: AE + Classif., ajuste fino − AE + Classif. | +2,04 | 0,72 | 15/15 | [+1,35; +2,75] | 0.001 | 0.006 |

## µ = 250 → 300, 2σ

| Modelo | 1 % dos rótulos (~60) | 10 % dos rótulos (~594) | 100 % dos rótulos (~todos) |
|---|---|---|---|
| Baseline | 81,78 ± 0,89 | 82,07 ± 0,74 | 83,45 ± 1,27 |
| DeepNN + Regul. (BN + dropout + L2) | 83,18 ± 1,15 | 86,05 ± 0,52 | 87,77 ± 0,33 |
| AE + Classif. | 81,80 ± 1,48 | 82,13 ± 0,80 | 83,25 ± 0,87 |
| AE + Classif., ajuste fino | 82,87 ± 1,23 | 85,14 ± 0,46 | 86,63 ± 0,37 |

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| 1 %: AE + Classif. − Baseline | +0,02 | 2,00 | 8/15 | [-0,34; +0,35] | 1.000 | 1.000 |
| 1 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -1,38 | 1,78 | 3/15 | [-1,73; -1,00] | 1.000 | 0.006 |
| 1 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,31 | 0,84 | 6/15 | [-0,56; -0,07] | 1.000 | 0.056 |
| 1 %: AE + Classif., ajuste fino − AE + Classif. | +1,07 | 1,73 | 11/15 | [+0,70; +1,42] | 1.000 | 0.006 |
| 10 %: AE + Classif. − Baseline | +0,06 | 1,19 | 6/15 | [-0,45; +0,47] | 1.000 | 1.000 |
| 10 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -3,92 | 1,07 | 0/15 | [-4,64; -3,21] | 1.4e-04 | 0.006 |
| 10 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -0,92 | 0,47 | 1/15 | [-1,18; -0,60] | 0.029 | 0.006 |
| 10 %: AE + Classif., ajuste fino − AE + Classif. | +3,01 | 1,15 | 15/15 | [+2,31; +3,79] | 0.003 | 0.006 |
| 100 %: AE + Classif. − Baseline | -0,20 | 1,51 | 5/15 | [-0,70; +0,28] | 1.000 | 1.000 |
| 100 %: AE + Classif. − DeepNN + Regul. (BN + dropout + L2) | -4,52 | 1,06 | 0/15 | [-5,31; -3,69] | 2.9e-05 | 0.006 |
| 100 %: AE + Classif., ajuste fino − DeepNN + Regul. (BN + dropout + L2) | -1,15 | 0,56 | 0/15 | [-1,58; -0,74] | 0.023 | 0.006 |
| 100 %: AE + Classif., ajuste fino − AE + Classif. | +3,37 | 0,89 | 15/15 | [+2,65; +4,15] | 1.1e-04 | 0.006 |

