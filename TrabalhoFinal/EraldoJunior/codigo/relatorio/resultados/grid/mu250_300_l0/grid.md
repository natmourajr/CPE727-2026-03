| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 84.21 ± 1.60 | 92 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 82.84 ± 1.19 | 81 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 86.39 ± 2.04 | 165 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 84.01 ± 1.75 | 90 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 88.69 ± 1.10 | 143 | 3 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 85.20 ± 2.36 | 114 | 1 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 88.60 ± 1.21 | 139 | 5 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 86.99 ± 3.13 | 181 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 88.92 ± 1.14 | 93 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 88.74 ± 1.05 | 153 | 3 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 88.97 ± 1.28 | 109 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 87.62 ± 2.49 | 144 | 4 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 89.53 ± 0.93 | 104 | 6 | **regra 1 EP** maior média |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 88.96 ± 1.09 | 104 | 3 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 89.08 ± 1.06 | 105 | 10 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 88.87 ± 1.22 | 145 | 9 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 89.41 ± 0.70 | 89 | 9 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 88.89 ± 1.11 | 79 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 | 8769 | 89.56 ± 0.82 | 58 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 8769 | 89.53 ± 0.81 | 59 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 8769 | 89.52 ± 0.75 | 56 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 | 8769 | 89.51 ± 0.85 | 59 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 8769 | 89.74 ± 0.68 | 76 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 8769 | 89.77 ± 0.70 | 68 | 2 | **regra 1 EP** |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 | 8769 | 89.68 ± 0.68 | 87 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 8769 | 89.60 ± 0.78 | 82 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 8769 | 89.62 ± 0.88 | 71 | 2 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 | 23745 | 89.75 ± 0.74 | 47 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 | 23745 | 89.69 ± 0.75 | 48 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 | 23745 | 89.68 ± 0.71 | 55 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 | 23745 | 89.84 ± 0.77 | 68 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 | 23745 | 89.79 ± 0.79 | 48 | 3 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 | 23745 | 89.95 ± 0.67 | 60 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 | 23745 | 89.72 ± 0.80 | 71 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 | 23745 | 89.74 ± 0.84 | 64 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 | 23745 | 89.80 ± 0.91 | 68 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 | 67969 | 89.55 ± 0.71 | 48 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 | 67969 | 89.55 ± 0.75 | 46 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 | 67969 | 89.73 ± 0.65 | 46 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 | 67969 | 90.02 ± 0.70 | 55 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 | 67969 | 89.96 ± 0.73 | 54 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 | 67969 | 89.99 ± 0.78 | 58 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 | 67969 | 89.80 ± 0.92 | 54 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 | 67969 | 90.02 ± 0.91 | 67 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 | 67969 | 90.06 ± 0.75 | 68 | 9 | maior média |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 83.07 ± 0.79 | 154 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 83.33 ± 1.74 | 109 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 83.51 ± 1.59 | 127 | 13 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 85.67 ± 2.43 | 154 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 85.43 ± 1.73 | 172 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 86.11 ± 1.51 | 120 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 85.54 ± 1.38 | 153 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 86.04 ± 1.41 | 113 | 12 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 83.66 ± 2.14 | 121 | 16 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 84.80 ± 2.64 | 124 | 17 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 83.26 ± 2.90 | 98 | 18 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 85.96 ± 1.64 | 130 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 84.13 ± 2.16 | 135 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 86.20 ± 2.86 | 147 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 85.53 ± 1.87 | 182 | 22 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 87.44 ± 1.51 | 205 | 22 | **regra 1 EP** maior média |
