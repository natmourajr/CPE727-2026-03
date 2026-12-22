# Auditoria dos dados e referências dummy e gradient boosting

Registro, seção 21. Integridade, divisão e quase-duplicatas olham o teste (exceção rotulada: sem notas de modelo, sem escolher nada). Distribuições e cinemática: só o desenvolvimento. Referências: ajuste e escolha só no desenvolvimento; teste só na avaliação final.

## A. Integridade

### Leitura e seleção (NTUPLEs lidos antes de completar os anéis com zeros)

| Condição | Amostra | Lidos | Eventos | Comprimento dos anéis (nº de clusters) | Removidos E_T < 15 | Removidos \|η\| ≥ 2,47 | Não finitos | Mantidos | Mantidos com < 100 anéis | (arquivo, EventNumber, posição) repetidos |
|---|---|---|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | sig | 9904 | 5999 | 18: 2007, 100: 7897 | 153 | 2086 | 0 | 7696 | 0 | 0 |
| µ = 0, sem corte | bkg | 6130 | 5993 | 18: 1284, 100: 4846 | 1149 | 1315 | 0 | 3921 | 0 | 0 |
| µ = 0, 2σ | sig | 9904 | 5999 | 18: 2007, 100: 7897 | 153 | 2086 | 0 | 7696 | 0 | 0 |
| µ = 0, 2σ | bkg | 6130 | 5993 | 18: 1284, 100: 4846 | 1149 | 1315 | 0 | 3921 | 0 | 0 |
| µ = 250 → 300, sem corte | sig | 6576 | 3998 | 18: 1326, 100: 5250 | 451 | 1378 | 0 | 4868 | 0 | 0 |
| µ = 250 → 300, sem corte | bkg | 4080 | 3984 | 18: 863, 100: 3217 | 881 | 886 | 0 | 2567 | 0 | 0 |
| µ = 250 → 300, sem corte | test_sig | 3312 | 1997 | 18: 681, 100: 2631 | 216 | 708 | 0 | 2449 | 0 | 0 |
| µ = 250 → 300, sem corte | test_bkg | 2033 | 1992 | 18: 435, 100: 1598 | 394 | 440 | 0 | 1304 | 0 | 0 |
| µ = 250 → 300, 2σ | sig | 6576 | 3998 | 18: 1326, 100: 5250 | 451 | 1378 | 0 | 4868 | 0 | 0 |
| µ = 250 → 300, 2σ | bkg | 4080 | 3984 | 18: 863, 100: 3217 | 881 | 886 | 0 | 2567 | 0 | 0 |
| µ = 250 → 300, 2σ | test_sig | 3312 | 1997 | 18: 681, 100: 2631 | 216 | 708 | 0 | 2449 | 0 | 0 |
| µ = 250 → 300, 2σ | test_bkg | 2033 | 1992 | 18: 435, 100: 1598 | 394 | 440 | 0 | 1304 | 0 | 0 |

Maior \|η\| com 100 anéis: 2.476; menor \|η\| com menos de 100: 2.538.

### Depois da seleção: tipos, valores, duplicatas

| Condição | N | Tipos (anéis / E_T / η / rótulo / evento / entrada) | NaN ou ±∞ | Anéis todos zero | Sentinelas −999 / −9999 / 9999 | Valores mais repetidos nos anéis | Anéis < 0 | Σ\|r\| (GeV): mín / 1 % / mediana / 99 % / máx | Clusters por evento |
|---|---|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | 11617 | float32 / float32 / float32 / int64 / int64 / float32 | 0 | 0 | 0 / 0 / 0 | 0 (137829×), 20 (4×), 727 (3×) | 28,6 % | 14.4 / 17.5 / 37.9 / 92.2 / 226.4 | 1: 5938, 2: 2838, 3: 1 |
| µ = 0, 2σ | 11617 | float32 / float32 / float32 / int64 / int64 / float32 | 0 | 0 | 0 / 0 / 0 | 0 (877643×), 386 (2×), 83.3 (2×) | 0,0 % | 9.4 / 14.2 / 34.0 / 88.1 / 222.9 | 1: 5938, 2: 2838, 3: 1 |
| µ = 250 → 300, sem corte | 11188 | float32 / float32 / float32 / int64 / int64 / float32 | 0 | 0 | 0 / 0 / 0 | 0 (128239×), 108 (4×), -80.5 (3×) | 35,1 % | 15.9 / 24.6 / 46.6 / 99.2 / 231.0 | 1: 5846, 2: 2668, 3: 2 |
| µ = 250 → 300, 2σ | 11188 | float32 / float32 / float32 / int64 / int64 / float32 | 0 | 0 | 0 / 0 / 0 | 0 (379919×), 385 (4×), 149 (4×) | 0,0 % | 15.1 / 27.7 / 49.0 / 103.8 / 233.1 | 1: 5846, 2: 2668, 3: 2 |

**Duplicatas exatas** (vetor de anéis inteiro; conjuntos de linhas iguais):

| Condição | Versão | Conjuntos | Dentro do dev | Dentro do teste | Dev ∩ teste | Entre eventos | Rótulo conflitante |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | brutos (MeV) | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 0, sem corte | normalizados | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 0, 2σ | brutos (MeV) | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 0, 2σ | normalizados | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 250 → 300, sem corte | brutos (MeV) | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 250 → 300, sem corte | normalizados | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 250 → 300, 2σ | brutos (MeV) | 0 | 0 | 0 | 0 | 0 | 0 |
| µ = 250 → 300, 2σ | normalizados | 0 | 0 | 0 | 0 | 0 | 0 |

**Cardinalidade** (desenvolvimento): anéis constantes e nº de valores distintos por anel.

| Condição | Anéis constantes | Valores distintos: mín / mediana / máx |
|---|---|---|
| µ = 0, sem corte | 0 | 2910 / 8476 / 9293 (de 9293 clusters) |
| µ = 0, 2σ | 0 | 21 / 1018 / 9293 (de 9293 clusters) |
| µ = 250 → 300, sem corte | 0 | 2349 / 6744 / 7435 (de 7435 clusters) |
| µ = 250 → 300, 2σ | 0 | 66 / 5300 / 7435 (de 7435 clusters) |

Shower shapes (só nos cortes de referência da análise exploratória):

| Condição | Variável | Tipo | mín | 1 % | 99 % | máx | < 0 | > 1 |
|---|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | eratio | float32 | 0.0125 | 0.108 | 0.975 | 0.99 | 0 | 0 |
| µ = 0, sem corte | reta | float32 | 0.265 | 0.546 | 0.982 | 1.07 | 0 | 13 |
| µ = 0, sem corte | rhad | float32 | -0.0849 | -0.0277 | 0.163 | 0.4 | 4347 | 0 |
| µ = 0, 2σ | eratio | float32 | 0.0125 | 0.108 | 0.975 | 0.99 | 0 | 0 |
| µ = 0, 2σ | reta | float32 | 0.265 | 0.546 | 0.982 | 1.07 | 0 | 13 |
| µ = 0, 2σ | rhad | float32 | -0.0849 | -0.0277 | 0.163 | 0.4 | 4347 | 0 |
| µ = 250 → 300, sem corte | eratio | float32 | 0.0103 | 0.0963 | 0.865 | 0.937 | 0 | 0 |
| µ = 250 → 300, sem corte | reta | float32 | -1.07 | 0.524 | 1.11 | 24.5 | 3 | 1124 |
| µ = 250 → 300, sem corte | rhad | float32 | -0.521 | -0.185 | 0.316 | 0.749 | 4380 | 0 |
| µ = 250 → 300, 2σ | eratio | float32 | 0.0103 | 0.0963 | 0.865 | 0.937 | 0 | 0 |
| µ = 250 → 300, 2σ | reta | float32 | -1.07 | 0.524 | 1.11 | 24.5 | 3 | 1124 |
| µ = 250 → 300, 2σ | rhad | float32 | -0.521 | -0.185 | 0.316 | 0.749 | 4380 | 0 |

### De onde vem cada zero (mesmos clusters, anéis sem corte × com corte 2σ)

Fração das entradas: **geometria** = zero já sem corte (anel sem célula); **corte 2σ** = não zero sem corte e zero com corte; **preenchimento** = posições completadas até 100 (clusters com < 100 anéis mantidos).

| Condição | Classe | PS | EM1 | EM2 | EM3 | HAD1 | HAD2 | HAD3 | Todas | Preenchimento |
|---|---|---|---|---|---|---|---|---|---|---|
| µ = 0 | elétrons | 22,4 + 73,7 | 13,9 + 67,0 | 0,0 + 40,0 | 0,1 + 92,0 | 17,4 + 73,8 | 6,6 + 84,2 | 19,5 + 77,1 | 12,5 + 68,7 | 0 clusters |
| µ = 0 | jatos | 20,0 + 75,8 | 11,2 + 51,1 | 0,0 + 13,2 | 0,2 + 79,9 | 18,9 + 52,8 | 8,4 + 66,3 | 21,4 + 70,1 | 10,7 + 53,8 | 0 clusters |
| µ = 250 → 300 | elétrons | 21,7 + 73,2 | 13,6 + 13,2 | 0,0 + 0,2 | 0,4 + 44,7 | 17,6 + 36,5 | 6,6 + 32,2 | 20,2 + 58,3 | 12,2 + 23,0 | 0 clusters |
| µ = 250 → 300 | jatos | 18,3 + 76,2 | 10,4 + 11,9 | 0,0 + 0,1 | 0,3 + 40,1 | 18,1 + 31,7 | 7,3 + 26,7 | 21,3 + 57,4 | 10,0 + 21,6 | 0 clusters |

(Cada célula: % geometria + % corte 2σ. Conferência, entradas que são zero sem corte e não zero com corte (esperado: 0): µ = 0: 1 de 1161700; µ = 250 → 300: 3 de 1118800.)

## Divisão e vazamento

| Condição | Eventos dev / teste | Eventos dev ∩ teste | Máx. eventos treino ∩ validação (15 folds) | Fração de sinal: dev / teste / validação (faixa) | Blocos de geração dev ∩ teste |
|---|---|---|---|---|---|
| µ = 0, sem corte | 7021 / 1756 | 0 | 0 | 66,2 / 66,3 / 66,2–66,3 % | — (teste = 1/5 dos eventos) |
| µ = 0, 2σ | 7021 / 1756 | 0 | 0 | 66,2 / 66,3 / 66,2–66,3 % | — (teste = 1/5 dos eventos) |
| µ = 250 → 300, sem corte | 5661 / 2855 | 0 | 0 | 65,5 / 65,3 / 65,4–65,5 % | nenhum |
| µ = 250 → 300, 2σ | 5661 / 2855 | 0 | 0 | 65,5 / 65,3 / 65,4–65,5 % | nenhum |

**Quase-duplicatas** (distância euclidiana nos anéis normalizados ao vizinho mais próximo; dev → dev procura o vizinho de **outro** evento):

| Condição | teste → dev: 1 % / 5 % / mediana | dev → dev: 1 % / 5 % / mediana | Teste abaixo do 1 % do dev | Distância zero |
|---|---|---|---|---|
| µ = 0, sem corte | 0.0139 / 0.0179 / 0.0312 | 0.0144 / 0.0183 / 0.0314 | 1,3 % | 0 |
| µ = 0, 2σ | 0.0080 / 0.0104 / 0.0203 | 0.0085 / 0.0107 / 0.0202 | 1,6 % | 0 |
| µ = 250 → 300, sem corte | 0.0455 / 0.0510 / 0.0750 | 0.0452 / 0.0498 / 0.0727 | 0,9 % | 0 |
| µ = 250 → 300, 2σ | 0.0333 / 0.0374 / 0.0573 | 0.0334 / 0.0367 / 0.0557 | 1,1 % | 0 |

## Distribuições, escalas e assimetria por anel (desenvolvimento)

| Condição | Anéis | Classe | Assimetria g₁: mediana \|g₁\| / mín / máx | Anéis com \|g₁\| > 2 | Curtose (excesso): mediana / máx | Fração < 0 | Fração zero |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | brutos | todos | 7.8 / -0.7 / 68.3 | 78 | 105 / 5703 | 28,7 % | 11,9 % |
| µ = 0, sem corte | brutos | elétrons | 0.1 / -1.5 / 20.9 | 15 | 2 / 1013 | 31,5 % | 12,4 % |
| µ = 0, sem corte | brutos | jatos | 5.4 / -0.4 / 41.6 | 84 | 46 / 2048 | 23,1 % | 10,8 % |
| µ = 0, sem corte | normalizados | todos | 7.4 / -1.2 / 32.7 | 74 | 85 / 1482 | 28,7 % | 11,9 % |
| µ = 0, sem corte | normalizados | elétrons | 0.2 / -1.8 / 12.6 | 13 | 4 / 481 | 31,5 % | 12,4 % |
| µ = 0, sem corte | normalizados | jatos | 4.7 / -0.8 / 20.4 | 76 | 33 / 551 | 23,1 % | 10,8 % |
| µ = 0, 2σ | brutos | todos | 11.7 / 1.3 / 76.2 | 95 | 196 / 6606 | 0,0 % | 75,6 % |
| µ = 0, 2σ | brutos | elétrons | 6.7 / 0.5 / 75.4 | 87 | 50 / 5826 | 0,0 % | 81,2 % |
| µ = 0, 2σ | brutos | jatos | 7.0 / 1.9 / 44.4 | 98 | 69 / 2238 | 0,0 % | 64,5 % |
| µ = 0, 2σ | normalizados | todos | 11.2 / 0.3 / 57.5 | 94 | 173 / 4348 | 0,0 % | 75,6 % |
| µ = 0, 2σ | normalizados | elétrons | 7.6 / 0.1 / 74.3 | 88 | 72 / 5701 | 0,0 % | 81,2 % |
| µ = 0, 2σ | normalizados | jatos | 6.9 / 0.6 / 35.6 | 94 | 67 / 1605 | 0,0 % | 64,5 % |
| µ = 250 → 300, sem corte | brutos | todos | 1.9 / -4.2 / 12.7 | 48 | 19 / 502 | 35,2 % | 11,7 % |
| µ = 250 → 300, sem corte | brutos | elétrons | 1.1 / -3.6 / 6.5 | 16 | 8 / 90 | 37,1 % | 12,5 % |
| µ = 250 → 300, sem corte | brutos | jatos | 2.5 / -7.1 / 11.2 | 63 | 16 / 310 | 31,7 % | 10,0 % |
| µ = 250 → 300, sem corte | normalizados | todos | 2.0 / -3.6 / 7.4 | 53 | 16 / 167 | 35,2 % | 11,7 % |
| µ = 250 → 300, sem corte | normalizados | elétrons | 1.1 / -3.2 / 6.8 | 20 | 10 / 163 | 37,1 % | 12,5 % |
| µ = 250 → 300, sem corte | normalizados | jatos | 2.2 / -5.6 / 6.0 | 58 | 13 / 141 | 31,7 % | 10,0 % |
| µ = 250 → 300, 2σ | brutos | todos | 4.1 / 1.4 / 17.0 | 94 | 34 / 643 | 0,0 % | 34,8 % |
| µ = 250 → 300, 2σ | brutos | elétrons | 2.8 / 0.7 / 17.4 | 81 | 15 / 331 | 0,0 % | 36,2 % |
| µ = 250 → 300, 2σ | brutos | jatos | 3.7 / 1.3 / 16.7 | 98 | 23 / 429 | 0,0 % | 32,2 % |
| µ = 250 → 300, 2σ | normalizados | todos | 3.7 / 0.4 / 18.6 | 91 | 24 / 398 | 0,0 % | 34,8 % |
| µ = 250 → 300, 2σ | normalizados | elétrons | 3.3 / 0.2 / 17.8 | 83 | 20 / 355 | 0,0 % | 36,2 % |
| µ = 250 → 300, 2σ | normalizados | jatos | 3.3 / 0.8 / 20.3 | 88 | 17 / 516 | 0,0 % | 32,2 % |

| Condição | Desvio por anel, maior / menor: brutos / normalizados | Autovalores ~0 (normalizados / z-score) | Nº de condição (normalizados / z-score) | Pares \|r\| > 0,9 / 0,95 | VIF máx / mediana |
|---|---|---|---|---|---|
| µ = 0, sem corte | 318 / 189 | 0 / 0 | 4.43e+04 / 898 | 0 / 0 | 38.2 / 1.61 |
| µ = 0, 2σ | 1.22e+03 / 1.09e+03 | 1 / 1 | 1.51e+06 / 61.4 | 0 / 0 | 9.28e+12 / 3.82e+09 |
| µ = 250 → 300, sem corte | 119 / 77 | 0 / 0 | 1.64e+04 / 50.5 | 0 / 0 | 3.4 / 1.45 |
| µ = 250 → 300, 2σ | 897 / 629 | 1 / 1 | 4.81e+05 / 51.2 | 0 / 0 | 4.67e+12 / 6.89e+09 |

## E_T, η e µ por classe (desenvolvimento, descritivo)

| Condição | Variável | Elétrons: 10 / 50 / 90 % | Jatos: 10 / 50 / 90 % | KS | AUC da variável sozinha |
|---|---|---|---|---|---|
| µ = 0 | E_T (GeV) | 21.12 / 35.26 / 44.16 | 17.59 / 34.01 / 63.97 | 0.228 | 0.481 |
| µ = 0 | \|η\| | 0.26 / 1.21 / 2.20 | 0.26 / 1.16 / 2.20 | 0.041 | 0.516 |
| µ = 0 | µ | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.000 | 0.500 |
| µ = 250 → 300 | E_T (GeV) | 20.71 / 34.08 / 49.51 | 18.70 / 34.78 / 65.17 | 0.152 | 0.469 |
| µ = 250 → 300 | \|η\| | 0.26 / 1.21 / 2.20 | 0.24 / 1.11 / 2.15 | 0.062 | 0.530 |
| µ = 250 → 300 | µ | 255.00 / 259.00 / 264.00 | 255.00 / 259.00 / 264.00 | 0.010 | 0.506 |

## B. Referências que faltavam (15 modelos, mesmo teste)

SP máximo de teste (média ± desvio entre os 15 modelos); AUC de teste; P_D / P_F no Tight com o limiar da validação; SP no limiar de SP máximo **da validação**; piso analítico do dummy.

| Condição | Modelo | SP máx teste | AUC | Tight P_D / P_F | SP no limiar da validação | Piso analítico |
|---|---|---|---|---|---|---|
| µ = 0, sem corte | Dummy prior (nota constante) | 0,00 ± 0,00 | 0.500 | 100,0 / 100,0 | 0,00 | 0,00 |
| µ = 0, sem corte | Dummy stratified (nota aleatória) | 48,27 ± 1,13 | 0.497 | 100,0 / 100,0 | 48,27 | 48,63 |
| µ = 0, sem corte | Gradient boosting (100 anéis) | 96,45 ± 0,13 | 0.987 | 90,3 / 3,2 | 96,31 | — |
| µ = 0, 2σ | Dummy prior (nota constante) | 0,00 ± 0,00 | 0.500 | 100,0 / 100,0 | 0,00 | 0,00 |
| µ = 0, 2σ | Dummy stratified (nota aleatória) | 48,27 ± 1,13 | 0.497 | 100,0 / 100,0 | 48,27 | 48,63 |
| µ = 0, 2σ | Gradient boosting (100 anéis) | 96,50 ± 0,16 | 0.988 | 89,2 / 2,8 | 96,31 | — |
| µ = 250 → 300, sem corte | Dummy prior (nota constante) | 0,00 ± 0,00 | 0.500 | 100,0 / 100,0 | 0,00 | 0,00 |
| µ = 250 → 300, sem corte | Dummy stratified (nota aleatória) | 49,00 ± 0,67 | 0.503 | 100,0 / 100,0 | 49,00 | 48,76 |
| µ = 250 → 300, sem corte | Gradient boosting (100 anéis) | 88,43 ± 0,29 | 0.946 | 86,6 / 11,5 | 88,01 | — |
| µ = 250 → 300, 2σ | Dummy prior (nota constante) | 0,00 ± 0,00 | 0.500 | 100,0 / 100,0 | 0,00 | 0,00 |
| µ = 250 → 300, 2σ | Dummy stratified (nota aleatória) | 49,00 ± 0,67 | 0.503 | 100,0 / 100,0 | 49,00 | 48,76 |
| µ = 250 → 300, 2σ | Gradient boosting (100 anéis) | 88,10 ± 0,29 | 0.944 | 85,3 / 10,9 | 87,82 | — |

## Comparações pareadas (SP máximo de teste)

Δ = A − B, pareado modelo a modelo (mesmos 15 folds) e evento a evento. t pareado com a correção de Nadeau–Bengio (J = 15, ρ = 0.25; heurística aqui) e bootstrap por evento (B = 2000); Holm sobre as 3 primeiras comparações de cada condição; as de contexto têm p sem ajuste.

| Condição | Comparação | Δ (pontos) | ± (modelos) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido | p bootstrap |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | Gradient boosting (100 anéis) − Regressão logística | +1,09 | 0,15 | 15/15 | [+0,56; +1,67] | 8.9e-09 (Holm) | 0.002 (Holm) |
| µ = 0, sem corte | Gradient boosting (100 anéis) − Baseline (ajustado) | +1,05 | 0,11 | 15/15 | [+0,51; +1,59] | 2.3e-10 (Holm) | 0.002 (Holm) |
| µ = 0, sem corte | DeepNN + Regul. (ajustada) − Gradient boosting (100 anéis) | -0,57 | 0,21 | 0/15 | [-1,00; -0,17] | 2.4e-04 (Holm) | 0.002 (Holm) |
| µ = 0, sem corte | Regressão logística − Dummy stratified (nota aleatória) | +47,09 | 1,10 | 15/15 | [+46,05; +48,28] | 1.0e-19 | 5.0e-04 |
| µ = 0, sem corte | Baseline + BN (ajustado) − Gradient boosting (100 anéis) | -0,68 | 0,24 | 0/15 | [-1,14; -0,28] | 1.5e-04 | 0.001 |
| µ = 0, sem corte | DeepNN + Regul. (artigo) − Gradient boosting (100 anéis) | -0,58 | 0,25 | 0/15 | [-1,01; -0,16] | 0.001 | 0.006 |
| µ = 0, 2σ | Gradient boosting (100 anéis) − Regressão logística | +0,39 | 0,27 | 15/15 | [-0,01; +0,87] | 0.061 (Holm) | 0.168 (Holm) |
| µ = 0, 2σ | Gradient boosting (100 anéis) − Baseline (ajustado) | +0,17 | 0,30 | 10/15 | [-0,18; +0,61] | 0.321 (Holm) | 0.285 (Holm) |
| µ = 0, 2σ | DeepNN + Regul. (ajustada) − Gradient boosting (100 anéis) | +0,31 | 0,24 | 13/15 | [-0,05; +0,58] | 0.073 (Holm) | 0.184 (Holm) |
| µ = 0, 2σ | Regressão logística − Dummy stratified (nota aleatória) | +47,84 | 1,17 | 15/15 | [+46,83; +48,94] | 1.9e-19 | 5.0e-04 |
| µ = 0, 2σ | Baseline + BN (ajustado) − Gradient boosting (100 anéis) | +0,00 | 0,22 | 9/15 | [-0,36; +0,30] | 0.972 | 0.874 |
| µ = 0, 2σ | DeepNN + Regul. (artigo) − Gradient boosting (100 anéis) | +0,17 | 0,18 | 12/15 | [-0,20; +0,47] | 0.109 | 0.425 |
| µ = 250 → 300, sem corte | Gradient boosting (100 anéis) − Regressão logística | +3,96 | 0,37 | 15/15 | [+3,12; +4,77] | 3.8e-11 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, sem corte | Gradient boosting (100 anéis) − Baseline (ajustado) | +3,73 | 0,33 | 15/15 | [+2,91; +4,45] | 2.6e-11 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, sem corte | DeepNN + Regul. (ajustada) − Gradient boosting (100 anéis) | -1,63 | 0,38 | 0/15 | [-2,24; -0,97] | 2.5e-06 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, sem corte | Regressão logística − Dummy stratified (nota aleatória) | +35,47 | 0,62 | 15/15 | [+34,39; +36,87] | 1.6e-21 | 5.0e-04 |
| µ = 250 → 300, sem corte | Baseline + BN (ajustado) − Gradient boosting (100 anéis) | -2,54 | 0,46 | 0/15 | [-3,16; -1,86] | 1.1e-07 | 5.0e-04 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (artigo) − Gradient boosting (100 anéis) | -1,49 | 0,40 | 0/15 | [-2,11; -0,89] | 1.3e-05 | 5.0e-04 |
| µ = 250 → 300, 2σ | Gradient boosting (100 anéis) − Regressão logística | +2,02 | 0,39 | 15/15 | [+1,31; +2,81] | 7.9e-07 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, 2σ | Gradient boosting (100 anéis) − Baseline (ajustado) | +1,57 | 0,56 | 15/15 | [+0,98; +2,25] | 3.7e-04 (Holm) | 0.002 (Holm) |
| µ = 250 → 300, 2σ | DeepNN + Regul. (ajustada) − Gradient boosting (100 anéis) | -0,58 | 0,37 | 0/15 | [-1,13; -0,01] | 0.016 (Holm) | 0.044 (Holm) |
| µ = 250 → 300, 2σ | Regressão logística − Dummy stratified (nota aleatória) | +37,08 | 0,66 | 15/15 | [+35,99; +38,43] | 2.5e-21 | 5.0e-04 |
| µ = 250 → 300, 2σ | Baseline + BN (ajustado) − Gradient boosting (100 anéis) | -0,98 | 0,41 | 0/15 | [-1,63; -0,41] | 7.6e-04 | 0.001 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (artigo) − Gradient boosting (100 anéis) | -0,33 | 0,43 | 2/15 | [-0,92; +0,20] | 0.196 | 0.177 |

Tabela de todos os modelos (a da análise exploratória mais dummy, gradient boosting e, se houver, o protocolo da tese): `tabela_modelos_auditoria.csv`.

## Gradient boosting: escolha por fold (validação) e tempo

| Condição | Combinação escolhida: nº de folds | Tempo de ajuste da grade por fold (s): mín / mediana / máx |
|---|---|---|
| µ = 0, sem corte | 15 folhas, lr 0.05, 1000 it.: 3; 15 folhas, lr 0.1, 1000 it.: 2; 31 folhas, lr 0.05, 1000 it.: 1; 31 folhas, lr 0.1, 1000 it.: 2; 31 folhas, lr 0.1, 300 it.: 1; 63 folhas, lr 0.05, 1000 it.: 1; 63 folhas, lr 0.05, 300 it.: 1; 63 folhas, lr 0.1, 1000 it.: 2; 63 folhas, lr 0.1, 300 it.: 2 | 238 / 323 / 365 |
| µ = 0, 2σ | 31 folhas, lr 0.05, 1000 it.: 1; 31 folhas, lr 0.1, 1000 it.: 1; 31 folhas, lr 0.1, 300 it.: 2; 63 folhas, lr 0.05, 1000 it.: 3; 63 folhas, lr 0.05, 300 it.: 2; 63 folhas, lr 0.1, 1000 it.: 4; 63 folhas, lr 0.1, 300 it.: 2 | 190 / 247 / 301 |
| µ = 250 → 300, sem corte | 15 folhas, lr 0.05, 1000 it.: 1; 15 folhas, lr 0.05, 300 it.: 1; 31 folhas, lr 0.05, 100 it.: 1; 31 folhas, lr 0.05, 1000 it.: 1; 31 folhas, lr 0.05, 300 it.: 1; 31 folhas, lr 0.1, 100 it.: 1; 31 folhas, lr 0.1, 1000 it.: 2; 31 folhas, lr 0.1, 300 it.: 1; 63 folhas, lr 0.05, 1000 it.: 4; 63 folhas, lr 0.05, 300 it.: 1; 63 folhas, lr 0.1, 300 it.: 1 | 255 / 356 / 395 |
| µ = 250 → 300, 2σ | 15 folhas, lr 0.05, 1000 it.: 2; 15 folhas, lr 0.1, 1000 it.: 1; 31 folhas, lr 0.05, 1000 it.: 3; 31 folhas, lr 0.1, 1000 it.: 2; 31 folhas, lr 0.1, 300 it.: 2; 63 folhas, lr 0.05, 1000 it.: 1; 63 folhas, lr 0.05, 300 it.: 1; 63 folhas, lr 0.1, 1000 it.: 2; 63 folhas, lr 0.1, 300 it.: 1 | 236 / 310 / 348 |

