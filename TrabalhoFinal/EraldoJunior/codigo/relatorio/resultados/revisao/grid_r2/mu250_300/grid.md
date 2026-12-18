| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=64 | 511 | 87.21 ± 1.25 | 224 | 18 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=128 | 511 | 86.04 ± 1.88 | 179 | 7 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 84.98 ± 1.57 | 146 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 83.33 ± 1.13 | 132 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=64 | 511 | 87.36 ± 1.22 | 113 | 9 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=128 | 511 | 87.30 ± 1.26 | 134 | 6 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 86.81 ± 2.21 | 167 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 84.78 ± 1.73 | 148 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=64 | 511 | 87.48 ± 1.34 | 72 | 6 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=128 | 511 | 87.42 ± 1.22 | 74 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 87.37 ± 1.26 | 104 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 85.15 ± 2.32 | 105 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=64 | 511 | 87.59 ± 1.39 | 53 | 4 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=128 | 511 | 87.55 ± 1.31 | 58 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=256 | 511 | 87.55 ± 1.26 | 72 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=1024 | 511 | 87.45 ± 1.26 | 113 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=64 | 521 | 87.83 ± 1.23 | 56 | 5 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=128 | 521 | 87.77 ± 1.28 | 51 | 3 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=256 | 521 | 87.76 ± 1.26 | 74 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=1024 | 521 | 87.50 ± 1.25 | 143 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=64 | 521 | 87.94 ± 1.22 | 42 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=128 | 521 | 87.93 ± 1.24 | 50 | 3 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=256 | 521 | 87.81 ± 1.23 | 51 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=1024 | 521 | 87.86 ± 1.08 | 78 | 1 | atual |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=64 | 521 | 87.98 ± 1.28 | 38 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=128 | 521 | 87.85 ± 1.11 | 38 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=256 | 521 | 87.87 ± 1.34 | 37 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=1024 | 521 | 87.77 ± 1.26 | 61 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=64 | 521 | 88.08 ± 1.43 | 40 | 4 | **regra 1 EP** maior média |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=128 | 521 | 87.92 ± 1.50 | 37 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=256 | 521 | 87.90 ± 1.31 | 33 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=1024 | 521 | 87.72 ± 1.37 | 42 | 0 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=64 | 8577 | 87.72 ± 1.42 | 95 | 11 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=128 | 8577 | 87.52 ± 1.19 | 89 | 6 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 87.48 ± 1.13 | 122 | 4 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 87.17 ± 1.29 | 214 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=64 | 8577 | 87.76 ± 1.31 | 61 | 7 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=128 | 8577 | 87.69 ± 1.27 | 70 | 4 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 87.71 ± 1.23 | 82 | 3 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 87.58 ± 1.26 | 128 | 2 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=64 | 23297 | 87.93 ± 1.48 | 69 | 11 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=128 | 23297 | 87.85 ± 1.43 | 76 | 7 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 87.85 ± 1.34 | 98 | 5 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 87.01 ± 1.58 | 148 | 4 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=64 | 23297 | 88.47 ± 0.78 | 77 | 12 | **regra 1 EP** |
| DeepNN | hidden=128-64-32 lr=0.001 batch=128 | 23297 | 88.32 ± 0.81 | 78 | 7 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 87.89 ± 1.39 | 64 | 3 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 87.89 ± 1.32 | 102 | 3 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=64 | 67073 | 88.73 ± 0.72 | 112 | 27 | maior média |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=128 | 67073 | 87.99 ± 1.42 | 60 | 8 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 87.98 ± 1.38 | 69 | 7 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 87.84 ± 1.33 | 136 | 8 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=64 | 67073 | 88.44 ± 0.85 | 56 | 14 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=128 | 67073 | 88.39 ± 0.97 | 64 | 9 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 88.35 ± 0.92 | 63 | 6 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 87.92 ± 1.40 | 79 | 5 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=64 | 216065 | 88.65 ± 0.77 | 61 | 31 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=128 | 216065 | 88.68 ± 0.81 | 75 | 24 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=256 | 216065 | 88.61 ± 0.79 | 94 | 22 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=1024 | 216065 | 87.99 ± 1.41 | 97 | 15 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=64 | 216065 | 88.69 ± 0.81 | 54 | 29 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=128 | 216065 | 88.54 ± 0.86 | 51 | 17 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=256 | 216065 | 88.52 ± 1.02 | 55 | 13 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=1024 | 216065 | 88.28 ± 0.92 | 78 | 12 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 3873 | 89.01 ± 0.41 | 50 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 3873 | 88.83 ± 0.47 | 69 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 3873 | 88.67 ± 0.81 | 36 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 3873 | 88.30 ± 0.83 | 43 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 89.07 ± 0.49 | 51 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 88.86 ± 0.48 | 74 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 88.68 ± 0.65 | 36 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 88.73 ± 0.56 | 47 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 89.13 ± 0.51 | 56 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 89.03 ± 0.49 | 79 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 88.85 ± 0.63 | 38 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 88.78 ± 0.69 | 46 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 89.06 ± 0.66 | 48 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 89.01 ± 0.64 | 71 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 89.28 ± 0.56 | 54 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 88.75 ± 0.70 | 51 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 3873 | 88.75 ± 0.83 | 48 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 3873 | 88.63 ± 0.84 | 72 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 3873 | 88.92 ± 0.87 | 55 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 3873 | 88.60 ± 0.99 | 61 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 88.74 ± 0.96 | 48 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 88.83 ± 0.80 | 92 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 88.95 ± 0.71 | 51 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 88.81 ± 0.82 | 61 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 88.88 ± 0.91 | 52 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 88.82 ± 0.80 | 75 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 88.99 ± 0.62 | 43 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 88.96 ± 0.70 | 55 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 89.15 ± 0.76 | 61 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 89.03 ± 0.47 | 91 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 89.60 ± 0.69 | 69 | 3 | **regra 1 EP** maior média |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 89.08 ± 0.54 | 62 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 3873 | 88.62 ± 0.87 | 51 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 3873 | 88.61 ± 1.05 | 86 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 3873 | 88.68 ± 0.88 | 59 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 3873 | 88.54 ± 0.95 | 60 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 88.72 ± 0.93 | 61 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 88.44 ± 1.02 | 72 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 88.91 ± 0.64 | 66 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 88.80 ± 0.77 | 84 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 88.84 ± 0.78 | 66 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 88.70 ± 0.95 | 90 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 89.14 ± 0.49 | 81 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 88.75 ± 0.91 | 59 | 1 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 89.33 ± 0.97 | 84 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 88.98 ± 0.76 | 118 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 89.38 ± 1.20 | 77 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 89.17 ± 0.85 | 80 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 8769 | 89.02 ± 0.79 | 46 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 8769 | 88.90 ± 0.68 | 61 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 8769 | 88.51 ± 0.52 | 36 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 8769 | 88.49 ± 1.03 | 49 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 88.98 ± 0.91 | 45 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 88.98 ± 0.81 | 65 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 88.80 ± 0.72 | 36 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 88.76 ± 0.93 | 51 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 89.07 ± 0.71 | 44 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 88.94 ± 0.88 | 57 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 88.79 ± 0.82 | 35 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 88.65 ± 0.86 | 41 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 89.06 ± 0.88 | 41 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 88.95 ± 0.75 | 61 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 89.10 ± 0.75 | 50 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 88.66 ± 0.62 | 47 | 1 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 8769 | 89.02 ± 0.73 | 64 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 8769 | 88.73 ± 0.96 | 65 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 8769 | 88.64 ± 0.81 | 35 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 8769 | 88.57 ± 1.00 | 48 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 89.18 ± 0.66 | 65 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 88.95 ± 0.95 | 83 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 89.07 ± 0.89 | 52 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 88.88 ± 0.72 | 58 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 89.08 ± 0.80 | 64 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 89.06 ± 0.78 | 84 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 89.05 ± 0.86 | 43 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 88.90 ± 0.66 | 55 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 89.24 ± 0.49 | 48 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 89.15 ± 0.57 | 78 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 89.52 ± 0.60 | 57 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 88.99 ± 0.59 | 54 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 8769 | 88.79 ± 1.08 | 49 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 8769 | 88.73 ± 1.10 | 75 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 8769 | 88.86 ± 0.78 | 58 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 8769 | 88.56 ± 0.91 | 59 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 88.96 ± 0.89 | 59 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 88.80 ± 1.15 | 80 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 89.17 ± 0.54 | 64 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 88.88 ± 0.95 | 62 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 88.88 ± 0.92 | 47 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 89.07 ± 0.63 | 96 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 89.34 ± 0.58 | 53 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 88.73 ± 0.94 | 52 | 2 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 89.26 ± 0.63 | 61 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 88.97 ± 0.79 | 74 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 89.42 ± 0.81 | 70 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 89.33 ± 0.60 | 71 | 2 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 23745 | 88.92 ± 0.72 | 38 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 23745 | 88.92 ± 0.63 | 52 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 23745 | 88.66 ± 0.53 | 51 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 23745 | 88.10 ± 0.89 | 42 | 2 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 89.18 ± 0.63 | 35 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 89.02 ± 0.71 | 55 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 89.03 ± 0.60 | 35 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 88.54 ± 0.61 | 52 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 89.35 ± 0.70 | 35 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 88.98 ± 0.74 | 58 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 89.05 ± 0.79 | 35 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 88.61 ± 0.68 | 50 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 89.26 ± 0.78 | 42 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 88.98 ± 0.79 | 53 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 89.45 ± 0.69 | 44 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 88.75 ± 0.73 | 63 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 23745 | 89.16 ± 0.77 | 54 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 23745 | 88.97 ± 0.86 | 64 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 23745 | 89.17 ± 0.66 | 47 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 23745 | 88.87 ± 1.05 | 53 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 89.39 ± 0.85 | 59 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 89.14 ± 1.02 | 69 | 4 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 89.35 ± 0.63 | 45 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 88.99 ± 0.72 | 48 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 89.36 ± 0.89 | 48 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 89.14 ± 0.95 | 54 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 89.21 ± 0.70 | 34 | 3 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 89.21 ± 0.86 | 63 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 89.43 ± 0.78 | 47 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 89.16 ± 0.94 | 59 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 89.35 ± 0.67 | 56 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 89.11 ± 0.70 | 56 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 23745 | 89.07 ± 0.93 | 50 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 23745 | 88.96 ± 0.97 | 74 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 23745 | 89.14 ± 0.61 | 54 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 23745 | 88.65 ± 0.93 | 58 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 89.05 ± 0.89 | 51 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 89.02 ± 0.95 | 91 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 89.33 ± 0.51 | 59 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 89.11 ± 0.68 | 66 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 89.14 ± 0.91 | 58 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 89.23 ± 0.82 | 97 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 89.53 ± 0.77 | 48 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 89.54 ± 0.54 | 77 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 89.30 ± 0.67 | 73 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 89.33 ± 0.79 | 75 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 89.57 ± 0.97 | 59 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 89.56 ± 0.64 | 83 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 67969 | 89.00 ± 0.82 | 38 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 67969 | 88.76 ± 0.65 | 54 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 67969 | 88.78 ± 0.40 | 37 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 67969 | 88.20 ± 0.59 | 41 | 5 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 88.92 ± 0.79 | 40 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 88.86 ± 0.74 | 50 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 88.72 ± 0.70 | 43 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 88.64 ± 0.81 | 63 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 89.06 ± 0.75 | 39 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 88.88 ± 0.73 | 53 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 88.94 ± 0.65 | 44 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 88.65 ± 0.63 | 52 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 89.07 ± 0.87 | 37 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 88.78 ± 0.57 | 53 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 89.32 ± 0.82 | 46 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 88.68 ± 0.33 | 53 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 67969 | 89.21 ± 0.82 | 42 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 67969 | 89.14 ± 1.08 | 53 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 67969 | 89.07 ± 0.69 | 38 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 67969 | 88.55 ± 0.55 | 51 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 89.21 ± 0.74 | 42 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 89.20 ± 0.94 | 64 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 89.23 ± 0.83 | 38 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 88.87 ± 0.56 | 46 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 89.38 ± 0.75 | 44 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 89.13 ± 0.86 | 61 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 89.50 ± 0.95 | 37 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 89.00 ± 0.79 | 46 | 6 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 89.34 ± 0.69 | 49 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 89.12 ± 0.72 | 56 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 89.45 ± 0.58 | 59 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 89.10 ± 0.60 | 53 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 67969 | 89.38 ± 0.76 | 53 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 67969 | 89.36 ± 0.87 | 75 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 67969 | 89.18 ± 0.63 | 44 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 67969 | 88.95 ± 0.76 | 50 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 89.36 ± 0.80 | 60 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 89.30 ± 0.73 | 88 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 89.44 ± 0.71 | 46 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 89.25 ± 0.71 | 56 | 7 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 89.55 ± 0.78 | 66 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 89.36 ± 0.68 | 76 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 89.49 ± 0.64 | 46 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 89.34 ± 0.78 | 57 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 89.55 ± 0.53 | 49 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 89.30 ± 0.77 | 64 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 89.55 ± 0.85 | 76 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 89.55 ± 0.56 | 65 | 8 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 217857 | 88.82 ± 0.72 | 34 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 217857 | 88.66 ± 0.39 | 60 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 217857 | 88.50 ± 0.57 | 34 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 217857 | 88.20 ± 0.52 | 53 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 88.81 ± 0.61 | 54 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 88.70 ± 0.53 | 57 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 88.78 ± 0.61 | 31 | 10 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 88.29 ± 0.53 | 60 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 88.94 ± 0.92 | 43 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 88.73 ± 0.58 | 50 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 88.99 ± 0.75 | 33 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 88.38 ± 0.43 | 54 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 89.03 ± 0.62 | 37 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 88.81 ± 0.93 | 47 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 89.31 ± 0.66 | 49 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 88.77 ± 0.65 | 55 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 217857 | 89.30 ± 0.69 | 40 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 217857 | 89.32 ± 0.80 | 48 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 217857 | 88.73 ± 0.63 | 33 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 217857 | 88.71 ± 0.69 | 42 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 89.19 ± 0.83 | 37 | 13 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 89.18 ± 0.76 | 47 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 89.06 ± 0.67 | 39 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 88.81 ± 0.53 | 67 | 20 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 89.30 ± 0.85 | 34 | 12 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 89.16 ± 0.90 | 52 | 15 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 89.10 ± 0.51 | 49 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 88.84 ± 0.61 | 64 | 19 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 89.29 ± 0.63 | 47 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 89.09 ± 0.62 | 56 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 89.33 ± 0.76 | 53 | 19 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 89.28 ± 0.65 | 57 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 217857 | 89.44 ± 0.84 | 59 | 21 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 217857 | 89.48 ± 0.82 | 65 | 20 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 217857 | 89.23 ± 0.74 | 40 | 14 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 217857 | 88.87 ± 0.63 | 59 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 89.41 ± 0.82 | 43 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 89.35 ± 0.87 | 60 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 89.25 ± 0.85 | 44 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 89.14 ± 0.72 | 66 | 20 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 89.50 ± 0.79 | 43 | 16 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 89.50 ± 0.95 | 55 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 89.41 ± 0.73 | 47 | 17 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 89.16 ± 0.67 | 57 | 18 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 89.40 ± 0.88 | 51 | 19 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 89.58 ± 0.45 | 82 | 25 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 89.29 ± 0.81 | 61 | 22 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 89.29 ± 0.77 | 53 | 16 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 82.61 ± 2.53 | 78 | 11 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 84.33 ± 1.03 | 77 | 11 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=64-32 freeze=True | 11109 | 84.42 ± 0.69 | 128 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 83.67 ± 1.86 | 158 | 13 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 83.25 ± 3.10 | 100 | 12 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=64-32 freeze=True | 11497 | 86.30 ± 1.05 | 180 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 85.21 ± 1.04 | 166 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 86.01 ± 1.55 | 171 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=64-32 freeze=True | 12273 | 85.97 ± 1.70 | 160 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 85.80 ± 1.40 | 168 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 86.04 ± 1.62 | 125 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=64-32 freeze=True | 13825 | 86.65 ± 0.94 | 119 | 13 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=16 freeze=True | 11713 | 85.94 ± 1.07 | 185 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=32-16 freeze=True | 13281 | 86.64 ± 1.89 | 150 | 14 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=64-32 freeze=True | 16929 | 86.81 ± 2.04 | 131 | 14 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 84.25 ± 0.47 | 125 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 84.43 ± 0.42 | 114 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=64-32 freeze=True | 23877 | 84.26 ± 0.56 | 51 | 18 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 85.12 ± 1.03 | 191 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 85.16 ± 1.31 | 111 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=64-32 freeze=True | 24393 | 85.99 ± 1.51 | 121 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 85.13 ± 2.30 | 165 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 86.57 ± 0.97 | 134 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=64-32 freeze=True | 25425 | 86.88 ± 0.70 | 106 | 19 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 85.18 ± 1.70 | 135 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 86.81 ± 1.03 | 152 | 20 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=64-32 freeze=True | 27489 | 87.32 ± 1.08 | 147 | 21 | **regra 1 EP** |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=16 freeze=True | 26401 | 86.08 ± 1.10 | 163 | 21 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=32-16 freeze=True | 27969 | 87.12 ± 1.16 | 165 | 22 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=64-32 freeze=True | 31617 | 87.57 ± 1.46 | 183 | 22 | maior média |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=16 freeze=True | 59365 | 84.42 ± 0.75 | 130 | 34 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=32-16 freeze=True | 59973 | 85.06 ± 0.92 | 61 | 35 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=64-32 freeze=True | 61701 | 85.54 ± 0.90 | 95 | 39 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=16 freeze=True | 59945 | 83.20 ± 3.12 | 95 | 38 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=32-16 freeze=True | 60617 | 86.06 ± 1.64 | 154 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=64-32 freeze=True | 62473 | 86.38 ± 1.75 | 169 | 43 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=16 freeze=True | 61105 | 83.94 ± 1.66 | 61 | 37 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=32-16 freeze=True | 61905 | 87.07 ± 1.03 | 190 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=64-32 freeze=True | 64017 | 87.07 ± 2.39 | 172 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=16 freeze=True | 63425 | 85.03 ± 1.34 | 134 | 41 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=32-16 freeze=True | 64481 | 87.30 ± 1.66 | 163 | 41 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=64-32 freeze=True | 67105 | 87.50 ± 0.84 | 160 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=16 freeze=True | 68065 | 86.36 ± 0.81 | 200 | 44 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=32-16 freeze=True | 69633 | 86.81 ± 1.07 | 107 | 42 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=64-32 freeze=True | 73281 | 87.51 ± 1.06 | 152 | 43 |  |
