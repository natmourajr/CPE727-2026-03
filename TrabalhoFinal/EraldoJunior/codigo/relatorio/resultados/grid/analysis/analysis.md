# Grid search: configuração fixa × escolhidas (teste)

SP máximo e P_D / P_F no teste, média ± desvio entre os 5 folds (%). Fixa = rodada original (`results/<condição>`); regra 1 EP e maior média = fase 2 do grid search (`results/grid/<condição>`). A linha "maior média" só aparece quando difere da regra.

## µ = 0, sem corte

| Modelo | Configuração | Combinação | Parâmetros | SP máx val | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |
|---|---|---|---|---|---|---|---|---|
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` | 511 | 93.74 ± 0.43 | 94.00 ± 0.41 | 90.45 / 6.53 | 95.14 / 8.24 | 99.19 / 12.91 |
| Baseline | regra 1 EP = maior média | `hidden=5 lr=0.003 batch=256` | 511 | 95.09 ± 0.34 | 95.30 ± 0.07 | 89.79 / 4.85 | 95.99 / 6.50 | 99.13 / 9.44 |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` | 23297 | 95.00 ± 0.30 | 95.33 ± 0.20 | 90.67 / 4.72 | 95.58 / 6.25 | 99.04 / 8.88 |
| DeepNN | regra 1 EP = maior média | `hidden=256-128-64 lr=0.001 batch=256` | 67073 | 95.69 ± 0.38 | 95.71 ± 0.26 | 90.75 / 4.36 | 95.40 / 5.49 | 98.78 / 7.93 |
| DeepNN + Regul. | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001` | 23745 | 95.84 ± 0.32 | 95.88 ± 0.18 | 90.27 / 3.95 | 95.08 / 5.13 | 98.82 / 7.35 |
| DeepNN + Regul. | regra 1 EP | `hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001` | 8769 | 96.00 ± 0.22 | 96.09 ± 0.24 | 89.27 / 3.98 | 95.00 / 4.90 | 98.80 / 7.19 |
| DeepNN + Regul. | maior média | `hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001` | 23745 | 96.00 ± 0.26 | 95.98 ± 0.27 | 89.74 / 3.98 | 94.53 / 4.82 | 98.90 / 7.32 |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` | 8969 | 92.02 ± 2.04 | 93.76 ± 0.28 | 90.65 / 7.07 | 95.18 / 8.60 | 99.35 / 14.26 |
| AE + Classif. | regra 1 EP | `encoder=64-32 latent=32 head=32-16 freeze=True` | 11201 | 93.62 ± 0.48 | 94.05 ± 0.18 | 90.52 / 6.89 | 95.12 / 8.14 | 99.40 / 13.11 |
| AE + Classif. | maior média | `encoder=128-64 latent=32 head=32-16 freeze=True` | 24865 | 93.71 ± 0.37 | 94.07 ± 0.22 | 90.82 / 6.66 | 95.31 / 8.04 | 99.36 / 12.60 |

SP máx val: fase 1 (1 inicialização por fold). Desvios de P_D / P_F em `table.md` de cada pasta.

## µ = 0, 2σ

| Modelo | Configuração | Combinação | Parâmetros | SP máx val | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |
|---|---|---|---|---|---|---|---|---|
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` | 511 | 92.58 ± 0.27 | 93.17 ± 0.38 | 90.10 / 8.49 | 94.92 / 10.18 | 99.23 / 14.59 |
| Baseline | regra 1 EP = maior média | `hidden=5 lr=0.003 batch=256` | 511 | 95.85 ± 0.38 | 96.10 ± 0.12 | 90.49 / 4.00 | 95.00 / 5.13 | 99.29 / 7.53 |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` | 23297 | 96.05 ± 0.34 | 96.31 ± 0.15 | 90.56 / 3.57 | 94.86 / 4.67 | 99.03 / 6.73 |
| DeepNN | regra 1 EP = maior média | `hidden=256-128-64 lr=0.001 batch=256` | 67073 | 96.45 ± 0.42 | 96.60 ± 0.14 | 90.47 / 3.44 | 95.25 / 4.34 | 98.77 / 5.66 |
| DeepNN + Regul. | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001` | 23745 | 96.65 ± 0.47 | 96.72 ± 0.13 | 90.34 / 3.44 | 95.21 / 4.03 | 98.74 / 5.54 |
| DeepNN + Regul. | regra 1 EP = maior média | `hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001` | 8769 | 96.76 ± 0.43 | 96.72 ± 0.10 | 90.86 / 3.29 | 95.45 / 3.88 | 98.70 / 5.54 |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` | 8969 | 91.98 ± 0.51 | 93.55 ± 0.47 | 89.20 / 7.17 | 95.23 / 9.03 | 99.42 / 14.69 |
| AE + Classif. | regra 1 EP = maior média | `encoder=128-64 latent=16 head=32-16 freeze=True` | 23313 | 94.86 ± 0.53 | 95.53 ± 0.17 | 89.66 / 5.15 | 95.39 / 6.15 | 99.35 / 9.80 |

SP máx val: fase 1 (1 inicialização por fold). Desvios de P_D / P_F em `table.md` de cada pasta.

## µ = 250 → 300, sem corte

| Modelo | Configuração | Combinação | Parâmetros | SP máx val | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |
|---|---|---|---|---|---|---|---|---|
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` | 511 | 84.78 ± 1.73 | 82.97 ± 1.21 | 85.15 / 19.88 | 91.59 / 27.41 | 98.23 / 43.82 |
| Baseline | regra 1 EP = maior média | `hidden=5 lr=0.003 batch=256` | 511 | 87.37 ± 1.26 | 84.56 ± 0.13 | 84.84 / 16.50 | 90.83 / 22.25 | 98.38 / 36.59 |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` | 23297 | 87.89 ± 1.32 | 84.76 ± 0.33 | 84.65 / 16.13 | 90.69 / 21.90 | 98.33 / 35.81 |
| DeepNN | regra 1 EP = maior média | `hidden=256-128-64 lr=0.001 batch=256` | 67073 | 88.35 ± 0.92 | 85.92 ± 0.88 | 85.57 / 15.17 | 92.25 / 21.15 | 98.59 / 36.81 |
| DeepNN + Regul. | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001` | 23745 | 89.14 ± 1.02 | 86.94 ± 0.33 | 85.95 / 13.57 | 92.00 / 18.47 | 98.24 / 32.76 |
| DeepNN + Regul. | regra 1 EP | `hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001` | 8769 | 89.07 ± 0.63 | 86.59 ± 0.73 | 85.45 / 13.80 | 92.06 / 19.22 | 98.02 / 31.96 |
| DeepNN + Regul. | maior média | `hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0` | 67969 | 89.36 ± 0.87 | 86.81 ± 0.42 | 85.72 / 13.42 | 91.48 / 18.34 | 98.28 / 32.93 |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` | 8969 | 83.67 ± 1.86 | 82.60 ± 0.72 | 86.16 / 21.41 | 92.15 / 28.25 | 98.73 / 46.58 |
| AE + Classif. | regra 1 EP | `encoder=128-64 latent=16 head=32-16 freeze=True` | 23313 | 86.57 ± 0.97 | 84.95 ± 0.25 | 84.88 / 15.86 | 92.01 / 23.19 | 98.33 / 37.73 |
| AE + Classif. | maior média | `encoder=128-64 latent=32 head=32-16 freeze=True` | 24865 | 86.81 ± 1.03 | 84.65 ± 0.19 | 85.17 / 16.69 | 91.70 / 23.25 | 98.47 / 38.14 |

SP máx val: fase 1 (1 inicialização por fold). Desvios de P_D / P_F em `table.md` de cada pasta.

## µ = 250 → 300, 2σ

| Modelo | Configuração | Combinação | Parâmetros | SP máx val | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |
|---|---|---|---|---|---|---|---|---|
| Baseline | fixa | `hidden=5 lr=0.001 batch=1024` | 511 | 84.01 ± 1.75 | 82.56 ± 1.91 | 82.93 / 19.40 | 90.69 / 25.97 | 98.47 / 42.30 |
| Baseline | regra 1 EP = maior média | `hidden=5 lr=0.003 batch=256` | 511 | 88.69 ± 1.10 | 86.20 ± 0.25 | 82.59 / 12.48 | 90.85 / 18.80 | 98.26 / 32.24 |
| DeepNN | fixa | `hidden=128-64-32 lr=0.001 batch=1024` | 23297 | 88.96 ± 1.09 | 86.73 ± 0.36 | 83.21 / 11.99 | 91.07 / 17.75 | 98.21 / 31.14 |
| DeepNN | regra 1 EP = maior média | `hidden=128-64-32 lr=0.001 batch=256` | 23297 | 89.53 ± 0.93 | 87.07 ± 0.22 | 83.83 / 12.22 | 91.11 / 17.21 | 98.38 / 30.92 |
| DeepNN + Regul. | fixa | `hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001` | 23745 | 89.79 ± 0.79 | 87.95 ± 0.31 | 84.39 / 11.17 | 91.76 / 16.24 | 97.98 / 28.14 |
| DeepNN + Regul. | regra 1 EP | `hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001` | 8769 | 89.77 ± 0.70 | 87.55 ± 0.29 | 83.93 / 11.23 | 90.93 / 16.50 | 98.07 / 29.59 |
| DeepNN + Regul. | maior média | `hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001` | 67969 | 90.06 ± 0.75 | 87.85 ± 0.29 | 84.38 / 10.92 | 91.63 / 16.40 | 98.25 / 29.29 |
| AE + Classif. | fixa | `encoder=64-32 latent=8 head=16 freeze=True` | 8969 | 83.51 ± 1.59 | 83.12 ± 1.28 | 85.03 / 19.85 | 92.11 / 26.72 | 98.33 / 42.30 |
| AE + Classif. | regra 1 EP = maior média | `encoder=128-64 latent=32 head=32-16 freeze=True` | 24865 | 87.44 ± 1.51 | 85.52 ± 0.43 | 84.43 / 15.02 | 90.99 / 20.58 | 98.02 / 34.39 |

SP máx val: fase 1 (1 inicialização por fold). Desvios de P_D / P_F em `table.md` de cada pasta.

## Comparações pareadas no SP máximo de teste

Como em `scripts/paired_test.py`: Δ_k por fold no mesmo teste; t pareado, Nadeau–Bengio e bootstrap por evento (B = 2000); Holm dentro de cada bloco (coluna "n").

| Bloco | Comparação | ΔSP (pontos) | folds Δ > 0 | p t (Holm) | p NB (Holm) | IC 95 % bootstrap | p bootstrap (Holm) | n |
|---|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | Baseline (regra) − Baseline (fixa) | +1.30 ± 0.46 | 5/5 | 2.3e-02 | 9.9e-02 | [+0.78; +1.80] | 4.0e-03 | 8 |
| µ = 0, sem corte | DeepNN (regra) − DeepNN (fixa) | +0.38 ± 0.24 | 5/5 | 1.3e-01 | 4.0e-01 | [+0.14; +0.59] | 6.0e-03 | 8 |
| µ = 0, sem corte | DeepNN + Regul. (regra) − DeepNN + Regul. (fixa) | +0.20 ± 0.36 | 4/5 | 6.7e-01 | 1.0e+00 | [-0.02; +0.44] | 2.6e-01 | 8 |
| µ = 0, sem corte | AE + Classif. (regra) − AE + Classif. (fixa) | +0.29 ± 0.39 | 4/5 | 6.7e-01 | 1.0e+00 | [-0.09; +0.62] | 2.9e-01 | 8 |
| µ = 0, sem corte | DeepNN + Regul. (maior média) − DeepNN + Regul. (fixa) | +0.09 ± 0.29 | 3/5 | 6.7e-01 | 1.0e+00 | [-0.07; +0.30] | 2.9e-01 | 8 |
| µ = 0, sem corte | AE + Classif. (maior média) − AE + Classif. (fixa) | +0.31 ± 0.44 | 4/5 | 6.7e-01 | 1.0e+00 | [-0.02; +0.69] | 2.6e-01 | 8 |
| µ = 0, sem corte | DeepNN + Regul. (regra) − Baseline (regra) | +0.79 ± 0.26 | 5/5 | 2.1e-02 | 8.8e-02 | [+0.29; +1.23] | 4.0e-03 | 8 |
| µ = 0, sem corte | DeepNN + Regul. (maior média) − Baseline (maior média) | +0.67 ± 0.34 | 5/5 | 6.6e-02 | 2.4e-01 | [+0.21; +1.14] | 2.5e-02 | 8 |
| µ = 0, 2σ | Baseline (regra) − Baseline (fixa) | +2.94 ± 0.42 | 5/5 | 5.1e-04 | 2.5e-03 | [+2.17; +3.80] | 2.5e-03 | 5 |
| µ = 0, 2σ | DeepNN (regra) − DeepNN (fixa) | +0.28 ± 0.15 | 5/5 | 2.5e-02 | 9.2e-02 | [+0.04; +0.65] | 4.6e-02 | 5 |
| µ = 0, 2σ | DeepNN + Regul. (regra) − DeepNN + Regul. (fixa) | -0.00 ± 0.17 | 3/5 | 1.0e+00 | 1.0e+00 | [-0.17; +0.23] | 7.7e-01 | 5 |
| µ = 0, 2σ | AE + Classif. (regra) − AE + Classif. (fixa) | +1.98 ± 0.58 | 5/5 | 4.7e-03 | 2.1e-02 | [+1.43; +2.45] | 2.5e-03 | 5 |
| µ = 0, 2σ | DeepNN + Regul. (regra) − Baseline (regra) | +0.61 ± 0.14 | 5/5 | 2.4e-03 | 1.1e-02 | [+0.25; +1.07] | 2.5e-03 | 5 |
| µ = 250 → 300, sem corte | Baseline (regra) − Baseline (fixa) | +1.59 ± 1.16 | 5/5 | 1.4e-01 | 4.1e-01 | [+1.00; +2.22] | 4.0e-03 | 8 |
| µ = 250 → 300, sem corte | DeepNN (regra) − DeepNN (fixa) | +1.16 ± 0.82 | 5/5 | 1.4e-01 | 4.1e-01 | [+0.66; +1.57] | 4.0e-03 | 8 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (regra) − DeepNN + Regul. (fixa) | -0.35 ± 0.58 | 1/5 | 4.9e-01 | 8.3e-01 | [-0.62; -0.02] | 8.0e-02 | 8 |
| µ = 250 → 300, sem corte | AE + Classif. (regra) − AE + Classif. (fixa) | +2.35 ± 0.83 | 5/5 | 2.0e-02 | 8.3e-02 | [+1.72; +2.93] | 4.0e-03 | 8 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (maior média) − DeepNN + Regul. (fixa) | -0.13 ± 0.42 | 2/5 | 5.2e-01 | 8.3e-01 | [-0.39; +0.18] | 4.4e-01 | 8 |
| µ = 250 → 300, sem corte | AE + Classif. (maior média) − AE + Classif. (fixa) | +2.04 ± 0.89 | 5/5 | 3.5e-02 | 1.4e-01 | [+1.45; +2.66] | 4.0e-03 | 8 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (regra) − Baseline (regra) | +2.03 ± 0.69 | 5/5 | 2.0e-02 | 8.3e-02 | [+1.49; +2.59] | 4.0e-03 | 8 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (maior média) − Baseline (maior média) | +2.25 ± 0.44 | 5/5 | 2.7e-03 | 1.3e-02 | [+1.66; +2.84] | 4.0e-03 | 8 |
| µ = 250 → 300, 2σ | Baseline (regra) − Baseline (fixa) | +3.64 ± 1.70 | 5/5 | 3.5e-02 | 1.4e-01 | [+2.95; +4.40] | 3.5e-03 | 7 |
| µ = 250 → 300, 2σ | DeepNN (regra) − DeepNN (fixa) | +0.34 ± 0.27 | 5/5 | 1.0e-01 | 2.8e-01 | [+0.08; +0.54] | 1.4e-02 | 7 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (regra) − DeepNN + Regul. (fixa) | -0.41 ± 0.18 | 0/5 | 3.5e-02 | 1.4e-01 | [-0.62; -0.14] | 1.2e-02 | 7 |
| µ = 250 → 300, 2σ | AE + Classif. (regra) − AE + Classif. (fixa) | +2.40 ± 1.45 | 5/5 | 6.2e-02 | 2.1e-01 | [+1.90; +2.95] | 3.5e-03 | 7 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (maior média) − DeepNN + Regul. (fixa) | -0.11 ± 0.27 | 2/5 | 4.3e-01 | 5.9e-01 | [-0.30; +0.18] | 6.0e-01 | 7 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (regra) − Baseline (regra) | +1.34 ± 0.20 | 5/5 | 6.6e-04 | 3.2e-03 | [+0.88; +1.85] | 3.5e-03 | 7 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (maior média) − Baseline (maior média) | +1.64 ± 0.13 | 5/5 | 6.1e-05 | 3.0e-04 | [+1.12; +2.22] | 3.5e-03 | 7 |
| µ = 0, regra: 2σ − sem corte | Baseline (2σ) − Baseline (sem corte) | +0.80 ± 0.15 | 5/5 | 1.1e-03 | 5.2e-03 | [+0.34; +1.28] | 2.0e-03 | 4 |
| µ = 0, regra: 2σ − sem corte | DeepNN (2σ) − DeepNN (sem corte) | +0.89 ± 0.23 | 5/5 | 2.0e-03 | 9.2e-03 | [+0.43; +1.41] | 2.0e-03 | 4 |
| µ = 0, regra: 2σ − sem corte | DeepNN + Regul. (2σ) − DeepNN + Regul. (sem corte) | +0.63 ± 0.22 | 5/5 | 3.2e-03 | 1.4e-02 | [+0.22; +1.16] | 3.0e-03 | 4 |
| µ = 0, regra: 2σ − sem corte | AE + Classif. (2σ) − AE + Classif. (sem corte) | +1.47 ± 0.34 | 5/5 | 1.8e-03 | 8.4e-03 | [+0.76; +2.16] | 2.0e-03 | 4 |
| µ = 0, maior média: 2σ − sem corte | Baseline (2σ) − Baseline (sem corte) | +0.80 ± 0.15 | 5/5 | 8.1e-04 | 3.9e-03 | [+0.33; +1.27] | 2.0e-03 | 4 |
| µ = 0, maior média: 2σ − sem corte | DeepNN (2σ) − DeepNN (sem corte) | +0.89 ± 0.23 | 5/5 | 2.0e-03 | 9.2e-03 | [+0.43; +1.44] | 2.0e-03 | 4 |
| µ = 0, maior média: 2σ − sem corte | DeepNN + Regul. (2σ) − DeepNN + Regul. (sem corte) | +0.74 ± 0.29 | 5/5 | 4.5e-03 | 1.8e-02 | [+0.28; +1.27] | 2.0e-03 | 4 |
| µ = 0, maior média: 2σ − sem corte | AE + Classif. (2σ) − AE + Classif. (sem corte) | +1.45 ± 0.18 | 5/5 | 2.1e-04 | 1.1e-03 | [+0.72; +2.05] | 2.0e-03 | 4 |
| µ = 250 → 300, regra: 2σ − sem corte | Baseline (2σ) − Baseline (sem corte) | +1.64 ± 0.28 | 5/5 | 7.6e-04 | 3.7e-03 | [+1.01; +2.23] | 2.0e-03 | 4 |
| µ = 250 → 300, regra: 2σ − sem corte | DeepNN (2σ) − DeepNN (sem corte) | +1.15 ± 0.85 | 5/5 | 5.2e-02 | 1.7e-01 | [+0.59; +1.69] | 2.0e-03 | 4 |
| µ = 250 → 300, regra: 2σ − sem corte | DeepNN + Regul. (2σ) − DeepNN + Regul. (sem corte) | +0.96 ± 0.62 | 5/5 | 5.2e-02 | 1.7e-01 | [+0.42; +1.46] | 2.0e-03 | 4 |
| µ = 250 → 300, regra: 2σ − sem corte | AE + Classif. (2σ) − AE + Classif. (sem corte) | +0.57 ± 0.32 | 5/5 | 4.7e-02 | 1.7e-01 | [+0.06; +1.10] | 3.3e-02 | 4 |
| µ = 250 → 300, maior média: 2σ − sem corte | Baseline (2σ) − Baseline (sem corte) | +1.64 ± 0.28 | 5/5 | 7.6e-04 | 3.7e-03 | [+1.01; +2.21] | 2.0e-03 | 4 |
| µ = 250 → 300, maior média: 2σ − sem corte | DeepNN (2σ) − DeepNN (sem corte) | +1.15 ± 0.85 | 5/5 | 3.9e-02 | 1.1e-01 | [+0.62; +1.69] | 2.0e-03 | 4 |
| µ = 250 → 300, maior média: 2σ − sem corte | DeepNN + Regul. (2σ) − DeepNN + Regul. (sem corte) | +1.04 ± 0.51 | 5/5 | 2.1e-02 | 7.6e-02 | [+0.56; +1.53] | 2.0e-03 | 4 |
| µ = 250 → 300, maior média: 2σ − sem corte | AE + Classif. (2σ) − AE + Classif. (sem corte) | +0.87 ± 0.28 | 5/5 | 6.6e-03 | 2.9e-02 | [+0.32; +1.42] | 2.0e-03 | 4 |

## Checagem da conclusão principal

Critério: Δ > 0 com p < 0,05 após Holm no Nadeau–Bengio e no bootstrap.

1. (regra) DeepNN + Regul. > Baseline: µ = 0, sem corte: não (+0.79); µ = 0, 2σ: sim (+0.61); µ = 250 → 300, sem corte: não (+2.03); µ = 250 → 300, 2σ: sim (+1.34).
1. (maior média) DeepNN + Regul. > Baseline: µ = 0, sem corte: não (+0.67); µ = 0, 2σ: sim (+0.61); µ = 250 → 300, sem corte: sim (+2.25); µ = 250 → 300, 2σ: sim (+1.64).
2. (regra) Corte 2σ − sem corte:
   - µ = 0, Baseline: +0.80 (p NB 0.0052, p bootstrap 0.002)
   - µ = 0, DeepNN: +0.89 (p NB 0.0092, p bootstrap 0.002)
   - µ = 0, DeepNN + Regul.: +0.63 (p NB 0.014, p bootstrap 0.003)
   - µ = 0, AE + Classif.: +1.47 (p NB 0.0084, p bootstrap 0.002)
   - µ = 250 → 300, Baseline: +1.64 (p NB 0.0037, p bootstrap 0.002)
   - µ = 250 → 300, DeepNN: +1.15 (p NB 0.17, p bootstrap 0.002)
   - µ = 250 → 300, DeepNN + Regul.: +0.96 (p NB 0.17, p bootstrap 0.002)
   - µ = 250 → 300, AE + Classif.: +0.57 (p NB 0.17, p bootstrap 0.033)
2. (maior média) Corte 2σ − sem corte:
   - µ = 0, Baseline: +0.80 (p NB 0.0039, p bootstrap 0.002)
   - µ = 0, DeepNN: +0.89 (p NB 0.0092, p bootstrap 0.002)
   - µ = 0, DeepNN + Regul.: +0.74 (p NB 0.018, p bootstrap 0.002)
   - µ = 0, AE + Classif.: +1.45 (p NB 0.0011, p bootstrap 0.002)
   - µ = 250 → 300, Baseline: +1.64 (p NB 0.0037, p bootstrap 0.002)
   - µ = 250 → 300, DeepNN: +1.15 (p NB 0.11, p bootstrap 0.002)
   - µ = 250 → 300, DeepNN + Regul.: +1.04 (p NB 0.076, p bootstrap 0.002)
   - µ = 250 → 300, AE + Classif.: +0.87 (p NB 0.029, p bootstrap 0.002)
