| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 84.98 ± 1.57 | 146 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 83.33 ± 1.13 | 132 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 86.81 ± 2.21 | 167 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 84.78 ± 1.73 | 148 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 87.37 ± 1.26 | 104 | 2 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 85.15 ± 2.32 | 105 | 1 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 87.48 ± 1.13 | 122 | 5 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 87.17 ± 1.29 | 214 | 4 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 87.71 ± 1.23 | 82 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 87.58 ± 1.26 | 128 | 2 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 87.85 ± 1.34 | 98 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 87.01 ± 1.58 | 148 | 4 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 87.89 ± 1.39 | 64 | 4 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 87.89 ± 1.32 | 102 | 3 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 87.98 ± 1.38 | 69 | 7 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 87.84 ± 1.33 | 136 | 9 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 88.35 ± 0.92 | 63 | 6 | **regra 1 EP** maior média |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 87.92 ± 1.40 | 79 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 | 8769 | 88.90 ± 0.68 | 61 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 8769 | 88.98 ± 0.81 | 65 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 8769 | 88.94 ± 0.88 | 57 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 | 8769 | 88.73 ± 0.96 | 65 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 8769 | 88.95 ± 0.95 | 83 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 8769 | 89.06 ± 0.78 | 84 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 | 8769 | 88.73 ± 1.10 | 75 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 8769 | 88.80 ± 1.15 | 80 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 8769 | 89.07 ± 0.63 | 96 | 3 | **regra 1 EP** |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 | 23745 | 88.92 ± 0.63 | 52 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 23745 | 89.02 ± 0.71 | 55 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 23745 | 88.98 ± 0.74 | 58 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 | 23745 | 88.97 ± 0.86 | 64 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 23745 | 89.14 ± 1.02 | 69 | 4 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 23745 | 89.14 ± 0.95 | 54 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 | 23745 | 88.96 ± 0.97 | 74 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 23745 | 89.02 ± 0.95 | 91 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 23745 | 89.23 ± 0.82 | 97 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 | 67969 | 88.76 ± 0.65 | 54 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 | 67969 | 88.86 ± 0.74 | 50 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 | 67969 | 88.88 ± 0.73 | 53 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 | 67969 | 89.14 ± 1.08 | 53 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 | 67969 | 89.20 ± 0.94 | 64 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 | 67969 | 89.13 ± 0.86 | 61 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 | 67969 | 89.36 ± 0.87 | 75 | 10 | maior média |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 | 67969 | 89.30 ± 0.73 | 88 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 | 67969 | 89.36 ± 0.68 | 76 | 10 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 82.61 ± 2.53 | 78 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 84.33 ± 1.03 | 77 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 83.67 ± 1.86 | 158 | 13 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 83.25 ± 3.10 | 100 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 85.21 ± 1.04 | 166 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 86.01 ± 1.55 | 171 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 85.80 ± 1.40 | 168 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 86.04 ± 1.62 | 125 | 13 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 84.25 ± 0.47 | 125 | 16 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 84.43 ± 0.42 | 114 | 18 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 85.12 ± 1.03 | 191 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 85.16 ± 1.31 | 111 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 85.13 ± 2.30 | 165 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 86.57 ± 0.97 | 134 | 21 | **regra 1 EP** |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 85.18 ± 1.70 | 135 | 21 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 86.81 ± 1.03 | 152 | 21 | maior média |
