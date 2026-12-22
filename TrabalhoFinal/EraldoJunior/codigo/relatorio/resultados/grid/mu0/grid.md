| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 93.42 ± 0.47 | 75 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 93.65 ± 0.51 | 153 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 94.04 ± 0.66 | 111 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 93.74 ± 0.43 | 94 | 2 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 95.09 ± 0.34 | 146 | 5 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 94.16 ± 0.42 | 105 | 1 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 95.00 ± 0.32 | 152 | 12 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 94.51 ± 0.47 | 180 | 6 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 95.07 ± 0.32 | 92 | 8 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 94.90 ± 0.26 | 139 | 5 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 95.09 ± 0.29 | 124 | 14 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 94.81 ± 0.21 | 137 | 9 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 95.15 ± 0.35 | 84 | 9 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 95.00 ± 0.30 | 94 | 6 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 95.34 ± 0.31 | 117 | 20 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 94.87 ± 0.20 | 112 | 13 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 95.69 ± 0.38 | 103 | 16 | **regra 1 EP** maior média |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 95.19 ± 0.32 | 88 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 | 8769 | 95.89 ± 0.26 | 71 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 8769 | 95.84 ± 0.28 | 63 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 8769 | 95.89 ± 0.17 | 68 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 | 8769 | 95.93 ± 0.21 | 91 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 8769 | 95.86 ± 0.30 | 90 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 8769 | 95.92 ± 0.15 | 89 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 | 8769 | 95.81 ± 0.26 | 92 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 8769 | 95.84 ± 0.26 | 111 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 8769 | 96.00 ± 0.22 | 125 | 7 | **regra 1 EP** |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 | 23745 | 95.86 ± 0.21 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 23745 | 95.85 ± 0.21 | 50 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 23745 | 95.84 ± 0.28 | 57 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 | 23745 | 95.83 ± 0.30 | 54 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 23745 | 95.84 ± 0.32 | 58 | 7 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 23745 | 95.94 ± 0.23 | 85 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 | 23745 | 95.87 ± 0.27 | 83 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 23745 | 95.86 ± 0.29 | 87 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 23745 | 96.00 ± 0.26 | 97 | 12 | maior média |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 | 67969 | 95.75 ± 0.24 | 44 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 | 67969 | 95.79 ± 0.25 | 49 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 | 67969 | 95.88 ± 0.29 | 53 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 | 67969 | 95.86 ± 0.27 | 59 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 | 67969 | 95.84 ± 0.25 | 48 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 | 67969 | 95.92 ± 0.28 | 56 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 | 67969 | 95.83 ± 0.36 | 70 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 | 67969 | 95.84 ± 0.32 | 71 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 | 67969 | 95.96 ± 0.38 | 77 | 19 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 88.13 ± 5.95 | 39 | 18 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 91.92 ± 1.21 | 99 | 17 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 92.02 ± 2.04 | 189 | 21 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 93.37 ± 0.25 | 158 | 20 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 90.50 ± 3.03 | 159 | 20 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 93.45 ± 0.30 | 151 | 21 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 92.16 ± 2.20 | 220 | 24 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 93.62 ± 0.48 | 204 | 24 | **regra 1 EP** |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 90.93 ± 0.90 | 242 | 23 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 89.45 ± 4.61 | 58 | 21 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 92.95 ± 0.67 | 162 | 24 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 93.28 ± 0.44 | 105 | 24 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 90.19 ± 2.64 | 119 | 25 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 93.29 ± 0.63 | 134 | 28 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 92.64 ± 1.27 | 182 | 29 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 93.71 ± 0.37 | 205 | 29 | maior média |
