# O protocolo da tese para o Baseline e a rede principal

Até 5000 épocas (paciência = 5000: a tese não informa a paciência), 10 inicializações por fold (fica a de maior SP de validação), Xavier uniforme; mesmos 3 × 5 folds, sementes e teste da revisão e da análise exploratória.

| Condição | Modelo | SP máx teste | Tight P_D / P_F | Melhor época: mín / mediana / máx | Modelos com melhor época > 300 |
|---|---|---|---|---|---|
| µ = 0, sem corte | Baseline (protocolo da tese) | 95,53 ± 0,14 | 90,5 / 4,7 | 1022 / 4334 / 4910 | 15/15 |
| µ = 0, sem corte | Baseline + BN (protocolo da tese) | 95,40 ± 0,37 | 90,1 / 4,6 | 71 / 469 / 1410 | 11/15 |
| µ = 0, sem corte | DeepNN + Regul. (protocolo da tese) | 95,98 ± 0,27 | 89,7 / 4,3 | 258 / 434 / 1549 | 13/15 |
| µ = 0, 2σ | Baseline (protocolo da tese) | 96,55 ± 0,16 | 90,2 / 3,7 | 1306 / 3495 / 4705 | 15/15 |
| µ = 0, 2σ | Baseline + BN (protocolo da tese) | 96,19 ± 0,29 | 89,7 / 4,1 | 441 / 1521 / 4320 | 15/15 |
| µ = 0, 2σ | DeepNN + Regul. (protocolo da tese) | 96,59 ± 0,14 | 89,4 / 3,7 | 196 / 1460 / 4591 | 13/15 |
| µ = 250 → 300, sem corte | Baseline (protocolo da tese) | 85,45 ± 0,30 | 85,0 / 15,3 | 1483 / 3838 / 4698 | 15/15 |
| µ = 250 → 300, sem corte | Baseline + BN (protocolo da tese) | 85,61 ± 0,44 | 85,4 / 15,5 | 73 / 222 / 516 | 4/15 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (protocolo da tese) | 86,81 ± 0,54 | 85,2 / 13,4 | 28 / 94 / 2244 | 4/15 |
| µ = 250 → 300, 2σ | Baseline (protocolo da tese) | 86,83 ± 0,23 | 83,1 / 12,0 | 821 / 2109 / 4968 | 15/15 |
| µ = 250 → 300, 2σ | Baseline + BN (protocolo da tese) | 86,99 ± 0,33 | 82,9 / 11,6 | 70 / 181 / 595 | 3/15 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (protocolo da tese) | 87,44 ± 0,72 | 85,3 / 12,4 | 29 / 110 / 4915 | 6/15 |

## Comparações pareadas do protocolo da tese (SP máximo de teste)

Δ = A − B, pareado modelo a modelo (mesmos 15 folds) e evento a evento. t pareado com a correção de Nadeau–Bengio (J = 15, ρ = 0.25; heurística aqui) e bootstrap por evento (B = 2000); Holm sobre as 3 primeiras comparações de cada condição; as de contexto têm p sem ajuste.

| Condição | Comparação | Δ (pontos) | ± (modelos) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido | p bootstrap |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | Baseline (protocolo da tese) − Baseline (artigo) | +1,44 | 0,33 | 15/15 | [+0,84; +2,03] | 6.7e-06 (Holm) | 0.002 (Holm) |
| µ = 0, sem corte | Baseline (protocolo da tese) − Baseline (ajustado) | +0,13 | 0,20 | 11/15 | [-0,10; +0,33] | 0.271 (Holm) | 0.301 (Holm) |
| µ = 0, sem corte | DeepNN + Regul. (protocolo da tese) − Baseline (protocolo da tese) | +0,45 | 0,32 | 14/15 | [+0,04; +0,93] | 0.051 (Holm) | 0.076 (Holm) |
| µ = 0, sem corte | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (artigo) | +0,11 | 0,31 | 9/15 | [-0,20; +0,46] | 0.554 | 0.524 |
| µ = 0, sem corte | Baseline + BN (protocolo da tese) − Baseline + BN (artigo) | +0,09 | 0,57 | 8/15 | [-0,23; +0,41] | 0.781 | 0.619 |
| µ = 0, sem corte | Baseline + BN (protocolo da tese) − Baseline (protocolo da tese) | -0,13 | 0,31 | 6/15 | [-0,38; +0,12] | 0.460 | 0.303 |
| µ = 0, sem corte | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (ajustada) | +0,10 | 0,26 | 10/15 | [-0,20; +0,45] | 0.514 | 0.522 |
| µ = 0, sem corte | Baseline (protocolo da tese) − Regressão logística | +0,17 | 0,25 | 12/15 | [-0,02; +0,42] | 0.247 | 0.080 |
| µ = 0, sem corte | DeepNN + Regul. (protocolo da tese) − Gradient boosting (100 anéis) | -0,47 | 0,26 | 1/15 | [-0,90; -0,05] | 0.007 | 0.032 |
| µ = 0, 2σ | Baseline (protocolo da tese) − Baseline (artigo) | +3,09 | 0,74 | 15/15 | [+2,29; +3,80] | 9.3e-06 (Holm) | 0.002 (Holm) |
| µ = 0, 2σ | Baseline (protocolo da tese) − Baseline (ajustado) | +0,22 | 0,22 | 14/15 | [+0,02; +0,38] | 0.202 (Holm) | 0.050 (Holm) |
| µ = 0, 2σ | DeepNN + Regul. (protocolo da tese) − Baseline (protocolo da tese) | +0,04 | 0,26 | 10/15 | [-0,28; +0,37] | 0.800 (Holm) | 0.750 (Holm) |
| µ = 0, 2σ | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (artigo) | -0,09 | 0,22 | 5/15 | [-0,39; +0,18] | 0.466 | 0.523 |
| µ = 0, 2σ | Baseline + BN (protocolo da tese) − Baseline + BN (artigo) | +0,39 | 0,48 | 13/15 | [-0,03; +0,77] | 0.171 | 0.069 |
| µ = 0, 2σ | Baseline + BN (protocolo da tese) − Baseline (protocolo da tese) | -0,36 | 0,31 | 2/15 | [-0,63; -0,05] | 0.061 | 0.021 |
| µ = 0, 2σ | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (ajustada) | -0,23 | 0,13 | 1/15 | [-0,55; +0,08] | 0.006 | 0.168 |
| µ = 0, 2σ | Baseline (protocolo da tese) − Regressão logística | +0,44 | 0,19 | 15/15 | [+0,20; +0,62] | 0.001 | 5.0e-04 |
| µ = 0, 2σ | DeepNN + Regul. (protocolo da tese) − Gradient boosting (100 anéis) | +0,08 | 0,23 | 11/15 | [-0,32; +0,37] | 0.526 | 0.788 |
| µ = 250 → 300, sem corte | Baseline (protocolo da tese) − Baseline (artigo) | +2,41 | 1,07 | 15/15 | [+1,68; +3,12] | 0.004 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, sem corte | Baseline (protocolo da tese) − Baseline (ajustado) | +0,75 | 0,40 | 14/15 | [+0,33; +1,13] | 0.005 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, sem corte | DeepNN + Regul. (protocolo da tese) − Baseline (protocolo da tese) | +1,36 | 0,63 | 15/15 | [+0,92; +1,73] | 0.004 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, sem corte | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (artigo) | -0,13 | 0,56 | 8/15 | [-0,32; +0,03] | 0.687 | 0.092 |
| µ = 250 → 300, sem corte | Baseline + BN (protocolo da tese) − Baseline + BN (artigo) | +1,00 | 0,42 | 15/15 | [+0,59; +1,37] | 7.9e-04 | 5.0e-04 |
| µ = 250 → 300, sem corte | Baseline + BN (protocolo da tese) − Baseline (protocolo da tese) | +0,16 | 0,49 | 9/15 | [-0,12; +0,41] | 0.574 | 0.288 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (ajustada) | +0,00 | 0,49 | 10/15 | [-0,34; +0,28] | 0.986 | 0.852 |
| µ = 250 → 300, sem corte | Baseline (protocolo da tese) − Regressão logística | +0,98 | 0,25 | 15/15 | [+0,55; +1,43] | 6.1e-06 | 5.0e-04 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (protocolo da tese) − Gradient boosting (100 anéis) | -1,62 | 0,65 | 0/15 | [-2,28; -1,04] | 5.6e-04 | 5.0e-04 |
| µ = 250 → 300, 2σ | Baseline (protocolo da tese) − Baseline (artigo) | +3,37 | 1,18 | 15/15 | [+2,68; +4,05] | 4.8e-04 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, 2σ | Baseline (protocolo da tese) − Baseline (ajustado) | +0,29 | 0,58 | 9/15 | [+0,14; +0,45] | 0.382 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, 2σ | DeepNN + Regul. (protocolo da tese) − Baseline (protocolo da tese) | +0,61 | 0,68 | 12/15 | [+0,19; +1,05] | 0.265 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, 2σ | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (artigo) | -0,33 | 0,84 | 5/15 | [-0,58; -0,09] | 0.492 | 0.006 |
| µ = 250 → 300, 2σ | Baseline + BN (protocolo da tese) − Baseline + BN (artigo) | +0,69 | 0,44 | 14/15 | [+0,40; +0,98] | 0.014 | 5.0e-04 |
| µ = 250 → 300, 2σ | Baseline + BN (protocolo da tese) − Baseline (protocolo da tese) | +0,17 | 0,44 | 10/15 | [-0,06; +0,40] | 0.515 | 0.130 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (protocolo da tese) − DeepNN + Regul. (ajustada) | -0,09 | 0,76 | 7/15 | [-0,41; +0,20] | 0.843 | 0.496 |
| µ = 250 → 300, 2σ | Baseline (protocolo da tese) − Regressão logística | +0,74 | 0,37 | 15/15 | [+0,35; +1,11] | 0.003 | 5.0e-04 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (protocolo da tese) − Gradient boosting (100 anéis) | -0,67 | 0,91 | 4/15 | [-1,21; -0,18] | 0.216 | 0.008 |

## Curvas até 5000 épocas (1 inicialização × 5 folds, repetição 0)

| Condição | Modelo | Melhor época de validação (média dos folds) | SP val na época 300 → melhor → 5000 | Perda val: mínimo (época) → 5000 |
|---|---|---|---|---|
| µ = 0, sem corte | Baseline (protocolo da tese) | 4801 | 94,23 → 95,12 → 95,08 | 0.108 (2495) → 0.109 |
| µ = 0, sem corte | Baseline + BN (protocolo da tese) | 660 | 95,14 → 95,36 → 94,22 | 0.113 (445) → 0.243 |
| µ = 0, sem corte | DeepNN + Regul. (protocolo da tese) | 325 | 95,63 → 95,86 → 95,03 | 0.096 (51) → 0.204 |
| µ = 0, 2σ | Baseline (protocolo da tese) | 2753 | 94,04 → 96,19 → 96,03 | 0.091 (3099) → 0.092 |
| µ = 0, 2σ | Baseline + BN (protocolo da tese) | 577 | 95,73 → 96,11 → 95,41 | 0.096 (713) → 0.147 |
| µ = 0, 2σ | DeepNN + Regul. (protocolo da tese) | 152 | 96,28 → 96,57 → 96,24 | 0.084 (171) → 0.137 |
| µ = 250 → 300, sem corte | Baseline (protocolo da tese) | 945 | 86,28 → 87,47 → 87,23 | 0.222 (2182) → 0.224 |
| µ = 250 → 300, sem corte | Baseline + BN (protocolo da tese) | 149 | 86,53 → 87,28 → 84,44 | 0.235 (237) → 0.347 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (protocolo da tese) | 57 | 87,90 → 89,00 → 87,42 | 0.199 (47) → 0.508 |
| µ = 250 → 300, 2σ | Baseline (protocolo da tese) | 894 | 86,97 → 88,68 → 88,22 | 0.211 (1293) → 0.213 |
| µ = 250 → 300, 2σ | Baseline + BN (protocolo da tese) | 187 | 87,95 → 88,38 → 85,52 | 0.221 (233) → 0.323 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (protocolo da tese) | 31 | 88,39 → 89,74 → 87,80 | 0.188 (33) → 0.505 |

