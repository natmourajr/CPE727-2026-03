# Custo de inferência por RoI (revisão, item 6)

CPU: Intel(R) Xeon(R) CPU           E5620  @ 2.40GHz, 1 thread; torch 2.14.1+cpu, NumPy 2.5.4; mediana de 5000 chamadas. MACs = multiplicações-acumulações por inferência (BN dobrado na linear, custo zero). A latência com lote 1 em PyTorch é dominada pelo custo fixo de chamada; a de NumPy com BN dobrado mede melhor a conta em si.

| Modelo | Parâmetros | MACs | × baseline | PyTorch, lote 1 (µs) | NumPy, lote 1 (µs) | PyTorch, lote 1024 (µs por RoI) |
|---|---|---|---|---|---|---|
| Baseline (100-5-1) | 511 | 505 | 1× | 114.1 | 17.7 | 0.26 |
| Baseline + BN | 521 | 505 | 1× | 152.0 | 16.2 | 0.31 |
| DeepNN (128-64-32) | 23297 | 23072 | 46× | 194.2 | 42.0 | 3.18 |
| DeepNN + Regul. (128-64-32, BN) | 23745 | 23072 | 46× | 379.3 | 42.8 | 3.72 |
| AE + Classif. (64-32-8 + 16) | 8969 | 8848 | 18× | 214.1 | 43.0 | 1.53 |
| rodada 2, deep (100-256-128-64-1) | 67073 | 66624 | 132× | 217.0 | 57.6 | 8.18 |
| rodada 2, deep_reg (100-32-16-1, BN) | 3873 | 3728 | 7× | 268.4 | 26.8 | 0.93 |
| rodada 2, ae (encoder 128-64-64 + 64-32-1) | 31617 | 31264 | 62× | 266.1 | 59.9 | 4.37 |
| rodada 2, ae (encoder 128-64-32 + 64-32-1) | 27489 | 27168 | 54× | 263.5 | 58.6 | 3.94 |
| rodada 2, ae (encoder 64-32-16 + 64-32-1) | 12273 | 12064 | 24× | 253.6 | 52.6 | 2.17 |
