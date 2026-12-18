# Grid search, rodada 2 (revisão, seção 19.1)

Escolha só na validação (fase 1: 5 folds × 1 inicialização; regra do um erro-padrão). Fase 2: 3 × 5 folds × 3 inicializações. "Fixa" = a configuração do artigo retreinada na ablação com os mesmos folds e sementes (15 modelos), o que permite parear modelo a modelo. Teste de sempre.

## µ = 0, sem corte

| Modelo | Versão | Combinação | Parâm. | SP máx val (fase 1) | SP máx teste ± (folds) | IC 95 % | Rodada 1 (regra), teste | Bordas |
|---|---|---|---|---|---|---|---|---|
| Baseline | regra | `hidden=5 lr=0.01 batch=128` | 511 | 95,22 ± 0,34 | 95,40 ± 0,13 | [94,57; 96,34] | 95,30 (hidden=5 lr=0.003 batch=256) | lr=máx |
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` |  | 93,74 ± 0,43 | 94,09 ± 0,35 | [93,08; 95,21] |  | — |
| Baseline + BN | regra | `hidden=5 batchnorm=True lr=0.01 batch=64` | 521 | 95,64 ± 0,49 | 95,77 ± 0,19 | [94,96; 96,65] |  | lr=máx, batch=mín |
| Baseline + BN | fixa | `hidden=5 batchnorm=True lr=0.001 batch=1024` |  | 94,78 ± 0,41 | 95,31 ± 0,33 | [94,48; 96,24] |  | — |
| DeepNN | regra | `hidden=256-128-64 lr=0.001 batch=128` | 67073 | 95,76 ± 0,35 | 95,82 ± 0,20 | [94,99; 96,71] | 95,71 (hidden=256-128-64 lr=0.001 batch=256) | lr=máx |
| DeepNN | maior média | `hidden=512-256-128 lr=0.001 batch=64` | 216065 | 95,88 ± 0,40 | 95,96 ± 0,13 | [95,13; 96,83] |  | hidden=máx, lr=máx, batch=mín |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` |  | 95,00 ± 0,30 | 95,32 ± 0,13 | [94,48; 96,26] |  | — |
| DeepNN + Regul. (BN + dropout + L2) | regra | `hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256` | 3873 | 96,05 ± 0,24 | 95,88 ± 0,16 | [95,05; 96,76] | 96,09 (hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001) | hidden=mín, dropout=mín, lr=máx, batch=mín |
| DeepNN + Regul. (BN + dropout + L2) | maior média | `hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024` | 67969 | 96,12 ± 0,27 | 96,04 ± 0,18 | [95,22; 96,92] |  | dropout=máx, lr=máx, batch=máx |
| DeepNN + Regul. (BN + dropout + L2) | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024` |  | 95,84 ± 0,32 | 95,88 ± 0,18 | [95,07; 96,78] |  | — |
| AE + Classif. | regra | `encoder=128-64 latent=64 head=64-32 freeze=True` | 31617 | 94,03 ± 0,47 | 94,23 ± 0,21 | [93,25; 95,34] | 94,05 (encoder=64-32 latent=32 head=32-16 freeze=True) | latent=máx, head=máx |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` |  | 92,02 ± 2,04 | 93,37 ± 1,15 | [92,41; 94,55] |  | — |

Comparações (SP máximo de teste):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Baseline (regra) − Baseline (fixa) | +1,32 | 0,41 | 15/15 | [+0,80; +1,88] | 7.8e-04 | 0.007 |
| Baseline + BN (regra) − Baseline + BN (fixa) | +0,46 | 0,33 | 15/15 | [+0,11; +0,76] | 0.176 | 0.077 |
| DeepNN (regra) − DeepNN (fixa) | +0,50 | 0,24 | 15/15 | [+0,11; +0,84] | 0.030 | 0.126 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN + Regul. (BN + dropout + L2) (fixa) | +0,01 | 0,14 | 8/15 | [-0,13; +0,14] | 1.000 | 1.000 |
| AE + Classif. (regra) − AE + Classif. (fixa) | +0,86 | 1,15 | 13/15 | [+0,52; +1,18] | 1.000 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline (regra) | +0,48 | 0,24 | 14/15 | [+0,11; +0,88] | 0.030 | 0.128 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline + BN (regra) | +0,12 | 0,25 | 9/15 | [-0,06; +0,32] | 1.000 | 0.676 |
| Baseline + BN (regra) − Baseline (regra) | +0,37 | 0,22 | 14/15 | [+0,01; +0,68] | 0.082 | 0.220 |
| DeepNN (regra) − Baseline (regra) | +0,41 | 0,20 | 15/15 | [+0,03; +0,76] | 0.030 | 0.210 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (regra) | +0,07 | 0,28 | 10/15 | [-0,16; +0,28] | 1.000 | 1.000 |
| AE + Classif. (regra) − Baseline (regra) | -1,17 | 0,27 | 0/15 | [-1,79; -0,58] | 2.6e-05 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (maior média) − Baseline (regra) | +0,63 | 0,21 | 15/15 | [+0,18; +1,07] | 0.002 | 0.090 |
| DeepNN + Regul. (BN + dropout + L2) (maior média) − Baseline + BN (regra) | +0,27 | 0,26 | 13/15 | [+0,03; +0,52] | 0.525 | 0.182 |
| DeepNN (maior média) − Baseline (regra) | +0,55 | 0,21 | 15/15 | [+0,16; +0,91] | 0.005 | 0.060 |
| DeepNN + Regul. (BN + dropout + L2) (maior média) − DeepNN (maior média) | +0,08 | 0,22 | 8/15 | [-0,18; +0,34] | 1.000 | 1.000 |

## µ = 0, 2σ

| Modelo | Versão | Combinação | Parâm. | SP máx val (fase 1) | SP máx teste ± (folds) | IC 95 % | Rodada 1 (regra), teste | Bordas |
|---|---|---|---|---|---|---|---|---|
| Baseline | regra | `hidden=5 lr=0.01 batch=64` | 511 | 96,14 ± 0,50 | 96,33 ± 0,18 | [95,52; 97,20] | 96,10 (hidden=5 lr=0.003 batch=256) | lr=máx, batch=mín |
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` |  | 92,58 ± 0,27 | 93,46 ± 0,70 | [92,45; 94,56] |  | — |
| Baseline + BN | regra | `hidden=5 batchnorm=True lr=0.01 batch=128` | 521 | 96,27 ± 0,59 | 96,51 ± 0,13 | [95,75; 97,34] |  | lr=máx |
| Baseline + BN | fixa | `hidden=5 batchnorm=True lr=0.001 batch=1024` |  | 95,46 ± 0,41 | 95,80 ± 0,24 | [94,98; 96,72] |  | — |
| DeepNN | regra | `hidden=256-128-64 lr=0.001 batch=64` | 67073 | 96,61 ± 0,34 | 96,75 ± 0,13 | [95,95; 97,59] | 96,60 (hidden=256-128-64 lr=0.001 batch=256) | lr=máx, batch=mín |
| DeepNN | maior média | `hidden=512-256-128 lr=0.001 batch=64` | 216065 | 96,67 ± 0,41 | 96,77 ± 0,11 | [95,99; 97,58] |  | hidden=máx, lr=máx, batch=mín |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` |  | 96,05 ± 0,34 | 96,27 ± 0,12 | [95,46; 97,14] |  | — |
| DeepNN + Regul. (BN + dropout + L2) | regra | `hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024` | 3873 | 96,80 ± 0,36 | 96,82 ± 0,13 | [96,07; 97,63] | 96,72 (hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001) | hidden=mín, dropout=mín, weight_decay=máx, lr=mín, batch=máx |
| DeepNN + Regul. (BN + dropout + L2) | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024` |  | 96,65 ± 0,47 | 96,68 ± 0,13 | [95,94; 97,51] |  | — |
| AE + Classif. | regra | `encoder=128-64 latent=64 head=64-32 freeze=True` | 31617 | 95,32 ± 0,46 | 95,82 ± 0,27 | [94,96; 96,73] | 95,53 (encoder=128-64 latent=16 head=32-16 freeze=True) | latent=máx, head=máx |
| AE + Classif. | maior média | `encoder=256-128 latent=16 head=64-32 freeze=True` | 64017 | 95,53 ± 0,66 | 95,73 ± 0,23 | [94,93; 96,70] |  | encoder=máx, head=máx |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` |  | 91,98 ± 0,51 | 93,54 ± 1,58 | [92,53; 94,65] |  | — |

Comparações (SP máximo de teste):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Baseline (regra) − Baseline (fixa) | +2,87 | 0,71 | 15/15 | [+2,15; +3,59] | 6.0e-05 | 0.007 |
| Baseline + BN (regra) − Baseline + BN (fixa) | +0,71 | 0,28 | 15/15 | [+0,33; +1,07] | 0.006 | 0.011 |
| DeepNN (regra) − DeepNN (fixa) | +0,48 | 0,16 | 15/15 | [+0,14; +0,79] | 0.002 | 0.040 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN + Regul. (BN + dropout + L2) (fixa) | +0,14 | 0,17 | 12/15 | [-0,09; +0,36] | 0.520 | 0.752 |
| AE + Classif. (regra) − AE + Classif. (fixa) | +2,28 | 1,54 | 15/15 | [+1,67; +2,87] | 0.115 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline (regra) | +0,49 | 0,19 | 15/15 | [+0,21; +0,78] | 0.006 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline + BN (regra) | +0,31 | 0,13 | 14/15 | [+0,11; +0,48] | 0.011 | 0.011 |
| Baseline + BN (regra) − Baseline (regra) | +0,18 | 0,18 | 13/15 | [-0,09; +0,46] | 0.413 | 0.752 |
| DeepNN (regra) − Baseline (regra) | +0,42 | 0,23 | 14/15 | [+0,08; +0,74] | 0.038 | 0.090 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (regra) | +0,06 | 0,16 | 8/15 | [-0,17; +0,36] | 0.972 | 1.000 |
| AE + Classif. (regra) − Baseline (regra) | -0,51 | 0,34 | 1/15 | [-0,90; -0,16] | 0.115 | 0.040 |
| DeepNN (maior média) − Baseline (regra) | +0,44 | 0,23 | 15/15 | [+0,11; +0,74] | 0.038 | 0.090 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (maior média) | +0,05 | 0,16 | 9/15 | [-0,18; +0,31] | 0.972 | 1.000 |
| AE + Classif. (maior média) − Baseline (regra) | -0,60 | 0,31 | 0/15 | [-0,98; -0,17] | 0.035 | 0.027 |

## µ = 250 → 300, sem corte

| Modelo | Versão | Combinação | Parâm. | SP máx val (fase 1) | SP máx teste ± (folds) | IC 95 % | Rodada 1 (regra), teste | Bordas |
|---|---|---|---|---|---|---|---|---|
| Baseline | regra | `hidden=5 lr=0.01 batch=64` | 511 | 87,59 ± 1,39 | 84,70 ± 0,20 | [83,69; 86,01] | 84,56 (hidden=5 lr=0.003 batch=256) | lr=máx, batch=mín |
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` |  | 84,78 ± 1,73 | 83,04 ± 0,97 | [81,98; 84,39] |  | — |
| Baseline + BN | regra | `hidden=5 batchnorm=True lr=0.01 batch=64` | 521 | 88,08 ± 1,43 | 85,89 ± 0,33 | [84,93; 87,11] |  | lr=máx, batch=mín |
| Baseline + BN | fixa | `hidden=5 batchnorm=True lr=0.001 batch=1024` |  | 87,86 ± 1,08 | 84,61 ± 0,13 | [83,59; 85,94] |  | — |
| DeepNN | regra | `hidden=128-64-32 lr=0.001 batch=64` | 23297 | 88,47 ± 0,78 | 85,90 ± 0,37 | [84,92; 87,12] | 85,92 (hidden=256-128-64 lr=0.001 batch=256) | lr=máx, batch=mín |
| DeepNN | maior média | `hidden=256-128-64 lr=0.0003 batch=64` | 67073 | 88,73 ± 0,72 | 86,03 ± 0,60 | [85,04; 87,25] |  | lr=mín, batch=mín |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` |  | 87,89 ± 1,32 | 84,86 ± 0,39 | [83,82; 86,15] |  | — |
| DeepNN + Regul. (BN + dropout + L2) | regra | `hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256` | 3873 | 89,60 ± 0,69 | 86,81 ± 0,24 | [85,83; 88,05] | 86,59 (hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001) | hidden=mín, weight_decay=máx, lr=máx, batch=mín |
| DeepNN + Regul. (BN + dropout + L2) | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024` |  | 89,14 ± 1,02 | 86,94 ± 0,31 | [85,96; 88,17] |  | — |
| AE + Classif. | regra | `encoder=128-64 latent=32 head=64-32 freeze=True` | 27489 | 87,32 ± 1,08 | 84,94 ± 0,39 | [83,92; 86,29] | 84,95 (encoder=128-64 latent=16 head=32-16 freeze=True) | head=máx |
| AE + Classif. | maior média | `encoder=128-64 latent=64 head=64-32 freeze=True` | 31617 | 87,57 ± 1,46 | 85,33 ± 0,49 | [84,28; 86,63] |  | latent=máx, head=máx |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` |  | 83,67 ± 1,86 | 82,60 ± 0,73 | [81,59; 83,93] |  | — |

Comparações (SP máximo de teste):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Baseline (regra) − Baseline (fixa) | +1,66 | 0,99 | 15/15 | [+1,02; +2,34] | 0.048 | 0.007 |
| Baseline + BN (regra) − Baseline + BN (fixa) | +1,28 | 0,34 | 15/15 | [+0,84; +1,74] | 1.2e-04 | 0.007 |
| DeepNN (regra) − DeepNN (fixa) | +1,04 | 0,51 | 14/15 | [+0,59; +1,46] | 0.019 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN + Regul. (BN + dropout + L2) (fixa) | -0,13 | 0,30 | 5/15 | [-0,42; +0,20] | 0.729 | 0.770 |
| AE + Classif. (regra) − AE + Classif. (fixa) | +2,34 | 0,92 | 15/15 | [+1,74; +2,94] | 0.005 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline (regra) | +2,11 | 0,26 | 15/15 | [+1,55; +2,64] | 1.4e-08 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline + BN (regra) | +0,92 | 0,33 | 15/15 | [+0,58; +1,25] | 0.002 | 0.007 |
| Baseline + BN (regra) − Baseline (regra) | +1,19 | 0,41 | 15/15 | [+0,74; +1,62] | 0.002 | 0.007 |
| DeepNN (regra) − Baseline (regra) | +1,20 | 0,50 | 15/15 | [+0,68; +1,65] | 0.007 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (regra) | +0,91 | 0,45 | 15/15 | [+0,56; +1,30] | 0.019 | 0.007 |
| AE + Classif. (regra) − Baseline (regra) | +0,24 | 0,46 | 10/15 | [-0,30; +0,70] | 0.729 | 0.770 |
| DeepNN (maior média) − Baseline (regra) | +1,33 | 0,56 | 15/15 | [+0,86; +1,74] | 0.007 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (maior média) | +0,77 | 0,56 | 15/15 | [+0,43; +1,15] | 0.110 | 0.007 |
| AE + Classif. (maior média) − Baseline (regra) | +0,62 | 0,53 | 13/15 | [+0,11; +1,09] | 0.164 | 0.054 |

## µ = 250 → 300, 2σ

| Modelo | Versão | Combinação | Parâm. | SP máx val (fase 1) | SP máx teste ± (folds) | IC 95 % | Rodada 1 (regra), teste | Bordas |
|---|---|---|---|---|---|---|---|---|
| Baseline | regra | `hidden=5 lr=0.01 batch=128` | 511 | 88,82 ± 1,06 | 86,53 ± 0,47 | [85,56; 87,77] | 86,20 (hidden=5 lr=0.003 batch=256) | lr=máx |
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` |  | 84,01 ± 1,75 | 83,45 ± 1,27 | [82,45; 84,80] |  | — |
| Baseline + BN | regra | `hidden=5 batchnorm=True lr=0.001 batch=64` | 521 | 89,12 ± 1,06 | 87,12 ± 0,24 | [86,15; 88,29] |  | batch=mín |
| Baseline + BN | fixa | `hidden=5 batchnorm=True lr=0.001 batch=1024` |  | 88,65 ± 1,33 | 86,30 ± 0,35 | [85,33; 87,55] |  | — |
| DeepNN | regra | `hidden=128-64-32 lr=0.001 batch=64` | 23297 | 89,62 ± 0,72 | 87,20 ± 0,34 | [86,22; 88,39] | 87,07 (hidden=128-64-32 lr=0.001 batch=256) | lr=máx, batch=mín |
| DeepNN | maior média | `hidden=512-256-128 lr=0.001 batch=64` | 216065 | 89,77 ± 0,69 | 87,56 ± 0,38 | [86,63; 88,72] |  | hidden=máx, lr=máx, batch=mín |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` |  | 88,96 ± 1,09 | 86,79 ± 0,39 | [85,78; 88,01] |  | — |
| DeepNN + Regul. (BN + dropout + L2) | regra | `hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256` | 3873 | 90,16 ± 0,82 | 87,53 ± 0,17 | [86,58; 88,72] | 87,55 (hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001) | hidden=mín, weight_decay=máx, lr=máx, batch=mín |
| DeepNN + Regul. (BN + dropout + L2) | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024` |  | 89,79 ± 0,79 | 87,77 ± 0,33 | [86,81; 88,92] |  | — |
| AE + Classif. | regra | `encoder=64-32 latent=16 head=64-32 freeze=True` | 12273 | 87,44 ± 1,50 | 85,61 ± 0,52 | [84,59; 86,92] | 85,52 (encoder=128-64 latent=32 head=32-16 freeze=True) | encoder=mín, head=máx |
| AE + Classif. | maior média | `encoder=256-128 latent=64 head=64-32 freeze=True` | 73281 | 88,00 ± 1,53 | 85,96 ± 0,47 | [84,92; 87,23] |  | encoder=máx, latent=máx, head=máx |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` |  | 83,51 ± 1,59 | 83,25 ± 0,87 | [82,24; 84,62] |  | — |

Comparações (SP máximo de teste):

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| Baseline (regra) − Baseline (fixa) | +3,08 | 1,50 | 15/15 | [+2,43; +3,75] | 0.031 | 0.007 |
| Baseline + BN (regra) − Baseline + BN (fixa) | +0,82 | 0,35 | 15/15 | [+0,50; +1,12] | 0.014 | 0.007 |
| DeepNN (regra) − DeepNN (fixa) | +0,41 | 0,49 | 11/15 | [+0,16; +0,68] | 0.647 | 0.012 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN + Regul. (BN + dropout + L2) (fixa) | -0,25 | 0,43 | 4/15 | [-0,50; +0,04] | 0.648 | 0.184 |
| AE + Classif. (regra) − AE + Classif. (fixa) | +2,36 | 1,04 | 15/15 | [+1,84; +2,89] | 0.016 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline (regra) | +0,99 | 0,48 | 15/15 | [+0,59; +1,43] | 0.031 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − Baseline + BN (regra) | +0,40 | 0,33 | 13/15 | [+0,06; +0,81] | 0.458 | 0.105 |
| Baseline + BN (regra) − Baseline (regra) | +0,59 | 0,53 | 14/15 | [+0,29; +0,85] | 0.549 | 0.008 |
| DeepNN (regra) − Baseline (regra) | +0,67 | 0,65 | 14/15 | [+0,38; +0,97] | 0.549 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (regra) | +0,33 | 0,31 | 12/15 | [+0,03; +0,63] | 0.549 | 0.120 |
| AE + Classif. (regra) − Baseline (regra) | -0,92 | 0,83 | 2/15 | [-1,49; -0,36] | 0.549 | 0.008 |
| DeepNN (maior média) − Baseline (regra) | +1,03 | 0,63 | 13/15 | [+0,64; +1,46] | 0.110 | 0.007 |
| DeepNN + Regul. (BN + dropout + L2) (regra) − DeepNN (maior média) | -0,04 | 0,37 | 7/15 | [-0,32; +0,22] | 0.853 | 0.789 |
| AE + Classif. (maior média) − Baseline (regra) | -0,57 | 0,73 | 3/15 | [-1,10; -0,04] | 0.647 | 0.120 |

## Efeito do corte 2σ, modelos ajustados (regra)

| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | p bootstrap (Holm) |
|---|---|---|---|---|---|---|
| µ = 0: Baseline | +0,93 | 0,21 | 15/15 | [+0,43; +1,43] | 7.7e-06 | 0.003 |
| µ = 0: Baseline + BN | +0,74 | 0,23 | 15/15 | [+0,34; +1,21] | 8.4e-05 | 0.003 |
| µ = 0: DeepNN | +0,94 | 0,28 | 15/15 | [+0,48; +1,39] | 8.4e-05 | 0.003 |
| µ = 0: DeepNN + Regul. (BN + dropout + L2) | +0,93 | 0,22 | 15/15 | [+0,49; +1,38] | 1.0e-05 | 0.003 |
| µ = 0: AE + Classif. | +1,59 | 0,20 | 15/15 | [+0,90; +2,25] | 5.7e-09 | 0.003 |
| µ = 250 → 300: Baseline | +1,83 | 0,46 | 15/15 | [+1,21; +2,34] | 2.5e-05 | 0.003 |
| µ = 250 → 300: Baseline + BN | +1,23 | 0,36 | 15/15 | [+0,68; +1,70] | 9.4e-05 | 0.003 |
| µ = 250 → 300: DeepNN | +1,30 | 0,37 | 15/15 | [+0,82; +1,80] | 7.6e-05 | 0.003 |
| µ = 250 → 300: DeepNN + Regul. (BN + dropout + L2) | +0,72 | 0,31 | 15/15 | [+0,22; +1,20] | 0.002 | 0.006 |
| µ = 250 → 300: AE + Classif. | +0,67 | 0,57 | 13/15 | [+0,18; +1,15] | 0.057 | 0.006 |
