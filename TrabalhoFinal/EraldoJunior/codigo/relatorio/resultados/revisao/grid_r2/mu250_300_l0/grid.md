| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=64 | 511 | 87.25 ± 1.35 | 175 | 14 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=128 | 511 | 85.48 ± 1.89 | 135 | 6 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 84.21 ± 1.60 | 92 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 82.84 ± 1.19 | 81 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=64 | 511 | 88.70 ± 1.06 | 166 | 13 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=128 | 511 | 88.46 ± 1.09 | 189 | 7 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 86.39 ± 2.04 | 165 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 84.01 ± 1.75 | 90 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=64 | 511 | 88.74 ± 1.02 | 86 | 7 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=128 | 511 | 88.76 ± 1.09 | 110 | 5 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 88.69 ± 1.10 | 143 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 85.20 ± 2.36 | 114 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=64 | 511 | 88.64 ± 1.20 | 49 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=128 | 511 | 88.82 ± 1.06 | 64 | 3 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=256 | 511 | 88.77 ± 0.99 | 75 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=1024 | 511 | 88.59 ± 1.24 | 138 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=64 | 521 | 88.96 ± 1.04 | 87 | 8 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=128 | 521 | 88.76 ± 1.05 | 80 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=256 | 521 | 88.68 ± 1.29 | 88 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=1024 | 521 | 88.48 ± 1.30 | 158 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=64 | 521 | 89.12 ± 1.06 | 52 | 5 | **regra 1 EP** maior média |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=128 | 521 | 89.00 ± 0.90 | 58 | 3 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=256 | 521 | 88.84 ± 0.96 | 61 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=1024 | 521 | 88.65 ± 1.33 | 88 | 1 | atual |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=64 | 521 | 88.98 ± 1.06 | 40 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=128 | 521 | 89.07 ± 1.02 | 45 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=256 | 521 | 89.04 ± 0.87 | 48 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=1024 | 521 | 88.86 ± 1.00 | 65 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=64 | 521 | 88.99 ± 1.18 | 34 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=128 | 521 | 88.88 ± 1.17 | 39 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=256 | 521 | 88.98 ± 0.99 | 35 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=1024 | 521 | 88.78 ± 0.88 | 42 | 0 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=64 | 8577 | 89.00 ± 1.01 | 151 | 16 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=128 | 8577 | 88.71 ± 1.21 | 108 | 7 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 88.60 ± 1.21 | 139 | 5 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 86.99 ± 3.13 | 181 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=64 | 8577 | 89.23 ± 0.84 | 96 | 10 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=128 | 8577 | 88.97 ± 0.83 | 89 | 6 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 88.92 ± 1.14 | 93 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 88.74 ± 1.05 | 153 | 2 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=64 | 23297 | 89.26 ± 1.06 | 96 | 15 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=128 | 23297 | 89.22 ± 0.85 | 137 | 12 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 88.97 ± 1.28 | 109 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 87.62 ± 2.49 | 144 | 4 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=64 | 23297 | 89.62 ± 0.72 | 64 | 10 | **regra 1 EP** |
| DeepNN | hidden=128-64-32 lr=0.001 batch=128 | 23297 | 89.29 ± 1.11 | 70 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 89.53 ± 0.93 | 104 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 88.96 ± 1.09 | 104 | 3 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=64 | 67073 | 89.35 ± 0.92 | 75 | 18 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=128 | 67073 | 89.26 ± 0.99 | 92 | 13 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 89.08 ± 1.06 | 105 | 10 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 88.87 ± 1.22 | 145 | 9 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=64 | 67073 | 89.74 ± 0.79 | 66 | 17 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=128 | 67073 | 89.48 ± 0.75 | 70 | 10 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 89.41 ± 0.70 | 89 | 9 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 88.89 ± 1.11 | 79 | 5 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=64 | 216065 | 89.71 ± 0.65 | 84 | 43 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=128 | 216065 | 89.64 ± 0.71 | 95 | 31 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=256 | 216065 | 89.33 ± 0.97 | 92 | 21 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=1024 | 216065 | 89.00 ± 1.22 | 97 | 15 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=64 | 216065 | 89.77 ± 0.69 | 55 | 30 | maior média |
| DeepNN | hidden=512-256-128 lr=0.001 batch=128 | 216065 | 89.70 ± 0.72 | 62 | 20 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=256 | 216065 | 89.74 ± 0.65 | 77 | 18 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=1024 | 216065 | 89.29 ± 0.86 | 78 | 12 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 3873 | 89.54 ± 0.78 | 41 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 3873 | 89.53 ± 0.83 | 67 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 3873 | 89.44 ± 0.95 | 34 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 3873 | 89.55 ± 0.78 | 44 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 89.60 ± 0.80 | 45 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 89.54 ± 0.72 | 60 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 89.42 ± 0.78 | 37 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 89.67 ± 0.76 | 44 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 89.59 ± 0.87 | 47 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 89.57 ± 0.81 | 63 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 89.48 ± 0.82 | 39 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 89.62 ± 0.76 | 48 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 89.80 ± 0.94 | 48 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 89.80 ± 0.65 | 69 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 89.82 ± 0.80 | 50 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 89.51 ± 0.79 | 53 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 3873 | 89.61 ± 0.82 | 45 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 3873 | 89.59 ± 0.86 | 72 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 3873 | 89.59 ± 0.81 | 44 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 3873 | 89.47 ± 0.87 | 43 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 89.55 ± 0.82 | 49 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 89.58 ± 0.83 | 68 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 89.70 ± 0.78 | 40 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 89.58 ± 0.78 | 48 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 89.56 ± 0.84 | 54 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 89.55 ± 0.84 | 68 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 89.79 ± 0.86 | 40 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 89.60 ± 0.96 | 47 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 89.85 ± 0.88 | 45 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 89.85 ± 0.78 | 72 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 90.16 ± 0.82 | 60 | 3 | **regra 1 EP** maior média |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 89.76 ± 0.85 | 61 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 3873 | 89.60 ± 0.71 | 66 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 3873 | 89.63 ± 0.89 | 90 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 3873 | 89.58 ± 0.85 | 51 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 3873 | 89.52 ± 0.88 | 77 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 89.66 ± 0.68 | 77 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 89.46 ± 0.76 | 72 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 89.62 ± 0.82 | 51 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 89.61 ± 0.68 | 77 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 89.68 ± 0.80 | 66 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 89.46 ± 0.87 | 76 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 89.83 ± 0.90 | 47 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 89.83 ± 0.73 | 74 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 89.75 ± 1.06 | 68 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 89.80 ± 0.89 | 77 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 89.77 ± 1.07 | 53 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 89.87 ± 0.91 | 81 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 8769 | 89.64 ± 0.80 | 47 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 8769 | 89.56 ± 0.82 | 58 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 8769 | 89.35 ± 0.87 | 34 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 8769 | 89.36 ± 0.96 | 40 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 89.57 ± 0.92 | 43 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 89.53 ± 0.81 | 59 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 89.51 ± 0.73 | 34 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 89.64 ± 0.71 | 44 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 89.62 ± 0.79 | 41 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 89.52 ± 0.75 | 56 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 89.60 ± 0.75 | 37 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 89.56 ± 0.62 | 41 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 89.95 ± 0.82 | 52 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 89.72 ± 0.87 | 58 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 89.78 ± 0.91 | 44 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 89.52 ± 0.71 | 45 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 8769 | 89.68 ± 0.76 | 51 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 8769 | 89.51 ± 0.85 | 59 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 8769 | 89.58 ± 0.71 | 43 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 8769 | 89.65 ± 0.76 | 50 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 89.66 ± 0.86 | 49 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 89.74 ± 0.68 | 76 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 89.67 ± 0.84 | 42 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 89.64 ± 0.78 | 48 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 89.83 ± 0.75 | 46 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 89.77 ± 0.70 | 68 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 89.73 ± 0.79 | 39 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 89.73 ± 0.82 | 54 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 89.95 ± 0.87 | 59 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 89.84 ± 0.80 | 67 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 89.98 ± 0.96 | 61 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 89.74 ± 0.73 | 58 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 8769 | 89.63 ± 0.91 | 46 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 8769 | 89.68 ± 0.68 | 87 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 8769 | 89.64 ± 0.96 | 41 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 8769 | 89.54 ± 0.85 | 45 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 89.72 ± 0.84 | 52 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 89.60 ± 0.78 | 82 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 89.81 ± 0.85 | 43 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 89.64 ± 0.83 | 53 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 89.77 ± 0.76 | 57 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 89.62 ± 0.88 | 71 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 89.90 ± 0.83 | 58 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 89.72 ± 0.83 | 56 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 89.94 ± 0.76 | 71 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 89.79 ± 0.94 | 72 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 89.72 ± 1.11 | 51 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 89.93 ± 0.78 | 68 | 2 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 23745 | 89.76 ± 0.77 | 40 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 23745 | 89.75 ± 0.74 | 47 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 23745 | 89.56 ± 0.93 | 33 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 23745 | 88.94 ± 0.82 | 41 | 2 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 89.90 ± 0.71 | 39 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 89.69 ± 0.75 | 48 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 89.55 ± 0.74 | 31 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 89.39 ± 1.02 | 47 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 89.78 ± 0.73 | 36 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 89.68 ± 0.71 | 55 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 89.70 ± 0.61 | 38 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 89.31 ± 0.80 | 55 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 89.81 ± 0.86 | 39 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 89.65 ± 0.66 | 52 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 89.80 ± 0.87 | 44 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 89.53 ± 0.59 | 53 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 23745 | 89.80 ± 0.76 | 46 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 23745 | 89.84 ± 0.77 | 68 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 23745 | 89.53 ± 0.79 | 35 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 23745 | 89.53 ± 0.87 | 46 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 89.96 ± 0.82 | 57 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 89.79 ± 0.79 | 48 | 3 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 89.89 ± 0.72 | 38 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 89.66 ± 0.76 | 51 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 90.03 ± 0.92 | 37 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 89.95 ± 0.67 | 60 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 90.03 ± 0.83 | 45 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 89.66 ± 0.78 | 49 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 89.88 ± 0.77 | 48 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 89.91 ± 0.63 | 56 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 89.95 ± 0.60 | 69 | 16 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 89.80 ± 0.71 | 58 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 23745 | 89.77 ± 0.89 | 63 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 23745 | 89.72 ± 0.80 | 71 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 23745 | 89.73 ± 0.90 | 39 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 23745 | 89.58 ± 0.83 | 51 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 89.70 ± 0.81 | 44 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 89.74 ± 0.84 | 64 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 89.96 ± 0.78 | 52 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 89.89 ± 0.52 | 51 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 89.79 ± 0.83 | 50 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 89.80 ± 0.91 | 68 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 89.93 ± 0.64 | 74 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 89.87 ± 0.69 | 57 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 90.03 ± 0.86 | 60 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 89.93 ± 0.72 | 65 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 89.83 ± 1.21 | 71 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 89.97 ± 0.88 | 67 | 4 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 67969 | 89.65 ± 0.73 | 31 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 67969 | 89.55 ± 0.71 | 48 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 67969 | 89.38 ± 0.66 | 34 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 67969 | 88.86 ± 0.56 | 37 | 4 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 89.76 ± 0.72 | 33 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 89.55 ± 0.75 | 46 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 89.50 ± 0.54 | 31 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 89.05 ± 0.65 | 42 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 89.65 ± 0.54 | 35 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 89.73 ± 0.65 | 46 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 89.50 ± 0.63 | 43 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 89.07 ± 0.57 | 51 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 89.72 ± 0.75 | 38 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 89.56 ± 0.73 | 50 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 89.83 ± 0.80 | 56 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 89.43 ± 0.46 | 46 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 67969 | 90.02 ± 0.81 | 42 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 67969 | 90.02 ± 0.70 | 55 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 67969 | 89.83 ± 0.89 | 38 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 67969 | 89.52 ± 0.60 | 46 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 89.97 ± 0.83 | 51 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 89.96 ± 0.73 | 54 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 89.82 ± 0.59 | 34 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 89.61 ± 0.79 | 49 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 89.94 ± 0.84 | 35 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 89.99 ± 0.78 | 58 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 89.82 ± 0.77 | 40 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 89.55 ± 0.72 | 48 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 90.04 ± 0.81 | 44 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 89.88 ± 0.79 | 58 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 90.05 ± 1.16 | 59 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 89.77 ± 0.74 | 62 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 67969 | 90.00 ± 0.84 | 54 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 67969 | 89.80 ± 0.92 | 54 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 67969 | 89.72 ± 0.76 | 43 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 67969 | 89.74 ± 0.78 | 51 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 90.01 ± 0.86 | 52 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 90.02 ± 0.91 | 67 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 89.84 ± 0.68 | 44 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 90.00 ± 0.75 | 59 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 89.93 ± 0.87 | 47 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 90.06 ± 0.75 | 68 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 89.95 ± 0.77 | 51 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 89.91 ± 0.78 | 58 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 90.16 ± 0.73 | 69 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 89.98 ± 0.62 | 61 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 89.91 ± 1.09 | 67 | 19 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 89.95 ± 0.90 | 63 | 8 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 217857 | 89.64 ± 0.60 | 30 | 10 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 217857 | 89.22 ± 0.39 | 40 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 217857 | 89.33 ± 0.57 | 31 | 10 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 217857 | 88.84 ± 0.74 | 53 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 89.49 ± 0.76 | 30 | 10 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 89.18 ± 0.57 | 43 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 89.29 ± 0.60 | 33 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 88.74 ± 0.59 | 39 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 89.70 ± 0.63 | 33 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 89.37 ± 0.40 | 48 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 89.43 ± 0.58 | 42 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 89.01 ± 0.57 | 54 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 89.66 ± 0.72 | 42 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 89.37 ± 0.59 | 47 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 89.87 ± 0.80 | 54 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 89.47 ± 0.49 | 49 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 217857 | 89.85 ± 0.75 | 37 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 217857 | 89.71 ± 0.53 | 45 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 217857 | 89.66 ± 0.62 | 35 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 217857 | 89.28 ± 0.66 | 45 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 89.90 ± 0.69 | 40 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 89.76 ± 0.64 | 56 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 89.73 ± 0.43 | 34 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 89.30 ± 0.58 | 50 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 89.92 ± 0.58 | 36 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 89.85 ± 0.72 | 47 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 89.68 ± 0.70 | 40 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 89.46 ± 0.64 | 43 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 90.00 ± 0.79 | 49 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 89.78 ± 0.62 | 50 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 89.79 ± 0.94 | 61 | 26 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 89.78 ± 0.80 | 57 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 217857 | 90.00 ± 0.74 | 39 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 217857 | 90.00 ± 0.63 | 52 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 217857 | 89.76 ± 0.72 | 37 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 217857 | 89.79 ± 0.61 | 50 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 89.95 ± 0.69 | 41 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 89.96 ± 0.71 | 52 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 89.77 ± 0.69 | 41 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 89.78 ± 0.62 | 45 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 90.02 ± 0.81 | 50 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 89.98 ± 0.69 | 60 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 89.97 ± 0.84 | 52 | 19 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 89.73 ± 0.70 | 53 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 90.00 ± 0.77 | 68 | 24 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 89.86 ± 0.72 | 69 | 21 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 89.79 ± 1.01 | 58 | 21 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 89.94 ± 0.81 | 55 | 17 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 83.07 ± 0.79 | 154 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 83.33 ± 1.74 | 109 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=64-32 freeze=True | 11109 | 84.48 ± 0.98 | 145 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 83.51 ± 1.59 | 127 | 12 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 85.67 ± 2.43 | 154 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=64-32 freeze=True | 11497 | 86.85 ± 1.73 | 200 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 85.43 ± 1.73 | 172 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 86.11 ± 1.51 | 120 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=64-32 freeze=True | 12273 | 87.44 ± 1.50 | 199 | 14 | **regra 1 EP** |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 85.54 ± 1.38 | 153 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 86.04 ± 1.41 | 113 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=64-32 freeze=True | 13825 | 86.72 ± 1.63 | 158 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=16 freeze=True | 11713 | 85.73 ± 1.20 | 178 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=32-16 freeze=True | 13281 | 87.08 ± 1.24 | 203 | 15 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=64-32 freeze=True | 16929 | 87.79 ± 1.34 | 231 | 16 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 83.66 ± 2.14 | 121 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 84.80 ± 2.64 | 124 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=64-32 freeze=True | 23877 | 84.48 ± 1.83 | 86 | 18 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 83.26 ± 2.90 | 98 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 85.96 ± 1.64 | 130 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=64-32 freeze=True | 24393 | 86.32 ± 1.96 | 117 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 84.13 ± 2.16 | 135 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 86.20 ± 2.86 | 147 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=64-32 freeze=True | 25425 | 87.41 ± 1.36 | 170 | 21 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 85.53 ± 1.87 | 182 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 87.44 ± 1.51 | 205 | 22 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=64-32 freeze=True | 27489 | 87.57 ± 1.54 | 131 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=16 freeze=True | 26401 | 86.71 ± 1.43 | 275 | 23 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=32-16 freeze=True | 27969 | 87.18 ± 1.38 | 146 | 21 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=64-32 freeze=True | 31617 | 87.46 ± 1.21 | 140 | 22 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=16 freeze=True | 59365 | 82.66 ± 3.64 | 147 | 36 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=32-16 freeze=True | 59973 | 84.26 ± 1.65 | 70 | 36 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=64-32 freeze=True | 61701 | 86.01 ± 1.32 | 158 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=16 freeze=True | 59945 | 81.33 ± 4.90 | 78 | 37 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=32-16 freeze=True | 60617 | 87.16 ± 1.39 | 233 | 44 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=64-32 freeze=True | 62473 | 87.74 ± 1.64 | 228 | 44 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=16 freeze=True | 61105 | 83.25 ± 2.93 | 87 | 39 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=32-16 freeze=True | 61905 | 86.70 ± 1.72 | 153 | 41 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=64-32 freeze=True | 64017 | 87.75 ± 1.74 | 177 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=16 freeze=True | 63425 | 83.10 ± 3.05 | 92 | 39 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=32-16 freeze=True | 64481 | 86.97 ± 1.55 | 153 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=64-32 freeze=True | 67105 | 87.62 ± 1.26 | 184 | 43 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=16 freeze=True | 68065 | 86.56 ± 1.65 | 225 | 45 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=32-16 freeze=True | 69633 | 87.74 ± 1.49 | 173 | 44 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=64-32 freeze=True | 73281 | 88.00 ± 1.53 | 169 | 44 | maior média |
