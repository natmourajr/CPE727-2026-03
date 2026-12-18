| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 92.27 ± 0.37 | 68 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 92.49 ± 0.41 | 125 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 93.62 ± 1.60 | 132 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 92.58 ± 0.27 | 69 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 95.85 ± 0.38 | 215 | 7 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 93.25 ± 0.85 | 106 | 1 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 95.90 ± 0.33 | 210 | 17 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 93.90 ± 1.68 | 145 | 5 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 96.14 ± 0.42 | 136 | 11 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 95.94 ± 0.61 | 188 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 96.05 ± 0.40 | 128 | 14 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 95.98 ± 0.41 | 221 | 13 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 96.20 ± 0.46 | 90 | 8 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 96.05 ± 0.34 | 129 | 8 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 96.34 ± 0.46 | 135 | 24 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 96.06 ± 0.29 | 172 | 18 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 96.45 ± 0.42 | 77 | 14 | **regra 1 EP** maior média |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 96.22 ± 0.45 | 111 | 13 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 | 8769 | 96.64 ± 0.47 | 73 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 8769 | 96.67 ± 0.42 | 68 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 8769 | 96.72 ± 0.45 | 74 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 | 8769 | 96.56 ± 0.46 | 85 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 8769 | 96.62 ± 0.46 | 78 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 8769 | 96.76 ± 0.43 | 102 | 6 | **regra 1 EP** maior média |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 | 8769 | 96.50 ± 0.39 | 94 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 8769 | 96.59 ± 0.39 | 110 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 8769 | 96.71 ± 0.43 | 120 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 | 23745 | 96.70 ± 0.45 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 23745 | 96.68 ± 0.44 | 59 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 23745 | 96.68 ± 0.36 | 79 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 | 23745 | 96.60 ± 0.45 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 23745 | 96.65 ± 0.47 | 69 | 9 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 23745 | 96.69 ± 0.41 | 83 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 | 23745 | 96.55 ± 0.44 | 79 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 23745 | 96.60 ± 0.40 | 88 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 23745 | 96.67 ± 0.35 | 94 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 | 67969 | 96.66 ± 0.48 | 53 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 | 67969 | 96.72 ± 0.52 | 70 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 | 67969 | 96.71 ± 0.55 | 71 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 | 67969 | 96.69 ± 0.48 | 65 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 | 67969 | 96.71 ± 0.45 | 72 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 | 67969 | 96.70 ± 0.51 | 75 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 | 67969 | 96.58 ± 0.41 | 65 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 | 67969 | 96.60 ± 0.50 | 75 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 | 67969 | 96.63 ± 0.41 | 74 | 18 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 88.44 ± 2.54 | 130 | 19 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 93.03 ± 0.77 | 280 | 23 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 91.98 ± 0.51 | 192 | 20 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 93.12 ± 1.22 | 174 | 20 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 92.46 ± 2.38 | 222 | 22 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 94.02 ± 0.50 | 155 | 21 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 93.60 ± 0.20 | 266 | 23 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 93.63 ± 1.31 | 134 | 22 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 90.71 ± 1.19 | 188 | 21 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 90.76 ± 1.30 | 78 | 22 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 92.33 ± 1.81 | 197 | 25 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 93.96 ± 0.82 | 184 | 26 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 92.22 ± 4.31 | 211 | 27 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 94.86 ± 0.53 | 248 | 29 | **regra 1 EP** maior média |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 93.59 ± 0.78 | 219 | 31 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 94.85 ± 0.61 | 237 | 31 |  |
