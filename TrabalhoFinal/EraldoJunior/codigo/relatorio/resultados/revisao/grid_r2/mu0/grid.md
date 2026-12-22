| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=64 | 511 | 93.98 ± 0.97 | 118 | 18 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=128 | 511 | 93.69 ± 0.52 | 96 | 7 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 93.42 ± 0.47 | 75 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 93.65 ± 0.51 | 153 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=64 | 511 | 95.09 ± 0.30 | 138 | 20 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=128 | 511 | 94.27 ± 0.91 | 93 | 7 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 94.04 ± 0.66 | 111 | 5 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 93.74 ± 0.43 | 94 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=64 | 511 | 95.17 ± 0.36 | 99 | 13 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=128 | 511 | 95.11 ± 0.36 | 101 | 8 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 95.09 ± 0.34 | 146 | 6 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 94.16 ± 0.42 | 105 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=64 | 511 | 95.19 ± 0.35 | 50 | 7 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=128 | 511 | 95.22 ± 0.34 | 68 | 6 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=256 | 511 | 95.13 ± 0.33 | 76 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=1024 | 511 | 94.78 ± 0.32 | 109 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=64 | 521 | 95.27 ± 0.58 | 87 | 16 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=128 | 521 | 95.06 ± 0.44 | 97 | 8 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=256 | 521 | 94.85 ± 0.33 | 105 | 6 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=1024 | 521 | 94.69 ± 0.42 | 149 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=64 | 521 | 95.40 ± 0.53 | 58 | 11 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=128 | 521 | 95.25 ± 0.43 | 71 | 7 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=256 | 521 | 95.10 ± 0.56 | 72 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=1024 | 521 | 94.78 ± 0.41 | 80 | 1 | atual |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=64 | 521 | 95.57 ± 0.53 | 51 | 10 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=128 | 521 | 95.56 ± 0.44 | 74 | 7 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=256 | 521 | 95.42 ± 0.65 | 82 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=1024 | 521 | 94.92 ± 0.44 | 67 | 1 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=64 | 521 | 95.64 ± 0.49 | 51 | 10 | **regra 1 EP** maior média |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=128 | 521 | 95.54 ± 0.49 | 48 | 5 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=256 | 521 | 95.46 ± 0.54 | 60 | 3 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=1024 | 521 | 95.14 ± 0.55 | 54 | 1 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=64 | 8577 | 95.07 ± 0.29 | 84 | 18 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=128 | 8577 | 95.03 ± 0.31 | 106 | 14 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 95.00 ± 0.32 | 152 | 12 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 94.51 ± 0.47 | 180 | 5 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=64 | 8577 | 95.18 ± 0.40 | 59 | 12 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=128 | 8577 | 95.15 ± 0.39 | 96 | 13 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 95.07 ± 0.32 | 92 | 7 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 94.90 ± 0.26 | 139 | 5 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=64 | 23297 | 95.33 ± 0.57 | 101 | 34 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=128 | 23297 | 95.13 ± 0.34 | 102 | 18 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 95.09 ± 0.29 | 124 | 13 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 94.81 ± 0.21 | 137 | 8 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=64 | 23297 | 95.53 ± 0.49 | 81 | 27 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=128 | 23297 | 95.30 ± 0.45 | 69 | 14 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 95.15 ± 0.35 | 84 | 8 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 95.00 ± 0.30 | 94 | 5 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=64 | 67073 | 95.66 ± 0.37 | 99 | 48 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=128 | 67073 | 95.41 ± 0.39 | 101 | 30 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 95.34 ± 0.31 | 117 | 21 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 94.87 ± 0.20 | 112 | 14 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=64 | 67073 | 95.73 ± 0.30 | 55 | 28 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=128 | 67073 | 95.76 ± 0.35 | 68 | 21 | **regra 1 EP** |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 95.69 ± 0.38 | 103 | 20 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 95.19 ± 0.32 | 88 | 11 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=64 | 216065 | 95.77 ± 0.36 | 71 | 71 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=128 | 216065 | 95.72 ± 0.34 | 77 | 48 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=256 | 216065 | 95.68 ± 0.37 | 103 | 49 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=1024 | 216065 | 95.56 ± 0.35 | 150 | 46 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=64 | 216065 | 95.88 ± 0.40 | 54 | 56 | maior média |
| DeepNN | hidden=512-256-128 lr=0.001 batch=128 | 216065 | 95.83 ± 0.34 | 65 | 42 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=256 | 216065 | 95.79 ± 0.32 | 81 | 41 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=1024 | 216065 | 95.72 ± 0.37 | 124 | 39 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 3873 | 95.97 ± 0.16 | 75 | 8 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 3873 | 95.85 ± 0.29 | 80 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 3873 | 95.81 ± 0.24 | 59 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 3873 | 95.73 ± 0.21 | 62 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 95.90 ± 0.25 | 62 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 95.80 ± 0.29 | 73 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 95.89 ± 0.20 | 54 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 95.87 ± 0.23 | 53 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 95.86 ± 0.20 | 56 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 95.81 ± 0.24 | 81 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 96.05 ± 0.24 | 67 | 7 | **regra 1 EP** |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 95.92 ± 0.16 | 63 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 95.96 ± 0.24 | 62 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 95.93 ± 0.26 | 75 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 95.85 ± 0.38 | 57 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 95.98 ± 0.26 | 80 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 3873 | 95.88 ± 0.32 | 80 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 3873 | 95.75 ± 0.32 | 111 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 3873 | 95.86 ± 0.28 | 74 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 3873 | 95.69 ± 0.31 | 63 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 95.87 ± 0.30 | 75 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 95.71 ± 0.23 | 89 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 95.96 ± 0.34 | 76 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 95.94 ± 0.19 | 79 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 95.93 ± 0.30 | 75 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 95.87 ± 0.24 | 100 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 95.97 ± 0.33 | 60 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 95.89 ± 0.25 | 68 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 95.92 ± 0.25 | 75 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 96.02 ± 0.17 | 124 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 95.69 ± 0.26 | 67 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 95.85 ± 0.31 | 72 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 3873 | 95.69 ± 0.41 | 96 | 8 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 3873 | 95.62 ± 0.37 | 134 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 3873 | 95.85 ± 0.32 | 78 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 3873 | 95.67 ± 0.37 | 69 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 95.76 ± 0.33 | 102 | 9 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 95.61 ± 0.42 | 125 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 95.83 ± 0.25 | 76 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 95.87 ± 0.29 | 91 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 95.93 ± 0.32 | 111 | 11 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 95.80 ± 0.26 | 114 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 95.76 ± 0.33 | 63 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 95.88 ± 0.23 | 97 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 95.75 ± 0.24 | 98 | 10 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 95.72 ± 0.23 | 103 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 95.44 ± 0.26 | 59 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 95.70 ± 0.28 | 80 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 8769 | 95.93 ± 0.30 | 56 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 8769 | 95.89 ± 0.26 | 71 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 8769 | 95.91 ± 0.33 | 54 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 8769 | 95.88 ± 0.31 | 46 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 95.95 ± 0.30 | 57 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 95.84 ± 0.28 | 63 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 95.98 ± 0.28 | 50 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 95.78 ± 0.29 | 58 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 95.93 ± 0.26 | 57 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 95.89 ± 0.17 | 68 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 96.00 ± 0.34 | 69 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 95.88 ± 0.25 | 66 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 96.07 ± 0.28 | 82 | 10 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 96.01 ± 0.17 | 98 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 95.75 ± 0.36 | 62 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 96.00 ± 0.27 | 65 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 8769 | 95.90 ± 0.30 | 59 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 8769 | 95.93 ± 0.21 | 91 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 8769 | 95.90 ± 0.40 | 64 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 8769 | 95.84 ± 0.31 | 62 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 95.87 ± 0.29 | 61 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 95.86 ± 0.30 | 90 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 95.92 ± 0.32 | 58 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 96.02 ± 0.24 | 95 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 95.91 ± 0.29 | 65 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 95.92 ± 0.15 | 89 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 95.87 ± 0.38 | 52 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 95.96 ± 0.37 | 72 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 95.93 ± 0.28 | 87 | 11 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 96.03 ± 0.21 | 104 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 95.62 ± 0.28 | 58 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 95.98 ± 0.27 | 82 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 8769 | 95.89 ± 0.29 | 84 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 8769 | 95.81 ± 0.26 | 92 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 8769 | 95.89 ± 0.26 | 59 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 8769 | 95.81 ± 0.23 | 65 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 95.79 ± 0.21 | 67 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 95.84 ± 0.26 | 111 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 95.94 ± 0.32 | 59 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 95.93 ± 0.33 | 83 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 95.94 ± 0.26 | 83 | 11 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 96.00 ± 0.22 | 125 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 95.83 ± 0.26 | 62 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 96.01 ± 0.42 | 78 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 95.81 ± 0.27 | 80 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 95.97 ± 0.28 | 125 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 95.40 ± 0.28 | 59 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 95.78 ± 0.27 | 71 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 23745 | 95.88 ± 0.28 | 43 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 23745 | 95.86 ± 0.21 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 23745 | 95.82 ± 0.23 | 49 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 23745 | 95.78 ± 0.38 | 55 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 95.91 ± 0.25 | 44 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 95.85 ± 0.21 | 50 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 95.89 ± 0.30 | 56 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 95.77 ± 0.32 | 47 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 95.87 ± 0.32 | 43 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 95.84 ± 0.28 | 57 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 95.92 ± 0.31 | 64 | 14 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 95.86 ± 0.25 | 47 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 96.09 ± 0.17 | 91 | 19 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 95.88 ± 0.29 | 64 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 95.75 ± 0.29 | 60 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 95.98 ± 0.19 | 67 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 23745 | 95.96 ± 0.34 | 61 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 23745 | 95.83 ± 0.30 | 54 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 23745 | 95.84 ± 0.31 | 38 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 23745 | 95.77 ± 0.26 | 39 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 95.91 ± 0.27 | 51 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 95.84 ± 0.32 | 58 | 7 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 95.95 ± 0.28 | 52 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 95.88 ± 0.32 | 51 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 95.98 ± 0.26 | 68 | 14 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 95.94 ± 0.23 | 85 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 95.93 ± 0.29 | 56 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 95.91 ± 0.26 | 55 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 95.93 ± 0.28 | 73 | 15 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 95.95 ± 0.31 | 89 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 95.52 ± 0.21 | 53 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 95.77 ± 0.35 | 61 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 23745 | 95.88 ± 0.32 | 70 | 14 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 23745 | 95.87 ± 0.27 | 83 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 23745 | 95.97 ± 0.35 | 56 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 23745 | 95.86 ± 0.25 | 57 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 95.89 ± 0.30 | 61 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 95.86 ± 0.29 | 87 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 95.96 ± 0.32 | 62 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 95.88 ± 0.24 | 64 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 96.01 ± 0.32 | 87 | 18 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 96.00 ± 0.26 | 97 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 95.85 ± 0.33 | 60 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 96.01 ± 0.31 | 81 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 95.77 ± 0.26 | 67 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 95.92 ± 0.25 | 98 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 95.38 ± 0.25 | 49 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 95.70 ± 0.34 | 76 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 67969 | 95.88 ± 0.31 | 49 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 67969 | 95.75 ± 0.24 | 44 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 67969 | 95.81 ± 0.24 | 49 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 67969 | 95.71 ± 0.21 | 41 | 9 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 95.85 ± 0.22 | 42 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 95.79 ± 0.25 | 49 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 95.89 ± 0.19 | 49 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 95.73 ± 0.26 | 44 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 95.85 ± 0.29 | 44 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 95.88 ± 0.29 | 53 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 96.02 ± 0.16 | 78 | 40 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 95.85 ± 0.22 | 50 | 11 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 95.89 ± 0.18 | 80 | 25 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 95.94 ± 0.22 | 71 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 95.71 ± 0.36 | 55 | 21 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 95.83 ± 0.19 | 64 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 67969 | 95.83 ± 0.25 | 55 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 67969 | 95.86 ± 0.27 | 59 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 67969 | 95.89 ± 0.28 | 40 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 67969 | 95.84 ± 0.24 | 42 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 95.89 ± 0.27 | 53 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 95.84 ± 0.25 | 48 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 95.89 ± 0.31 | 43 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 95.80 ± 0.23 | 41 | 10 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 95.98 ± 0.23 | 55 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 95.92 ± 0.28 | 56 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 95.95 ± 0.23 | 70 | 33 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 95.89 ± 0.32 | 58 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 95.83 ± 0.23 | 73 | 24 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 95.90 ± 0.30 | 72 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 95.60 ± 0.27 | 66 | 41 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 95.74 ± 0.33 | 67 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 67969 | 95.90 ± 0.29 | 57 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 67969 | 95.83 ± 0.36 | 70 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 67969 | 95.90 ± 0.22 | 47 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 67969 | 95.84 ± 0.24 | 52 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 95.94 ± 0.35 | 64 | 22 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 95.84 ± 0.32 | 71 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 96.01 ± 0.30 | 76 | 24 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 95.93 ± 0.26 | 59 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 95.98 ± 0.31 | 63 | 21 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 95.96 ± 0.38 | 77 | 19 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 95.81 ± 0.31 | 61 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 96.12 ± 0.27 | 85 | 20 | maior média |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 95.77 ± 0.36 | 73 | 24 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 95.92 ± 0.28 | 97 | 22 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 95.34 ± 0.24 | 60 | 21 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 95.68 ± 0.35 | 78 | 19 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 217857 | 95.85 ± 0.23 | 41 | 27 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 217857 | 95.77 ± 0.23 | 46 | 24 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 217857 | 95.88 ± 0.17 | 52 | 34 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 217857 | 95.67 ± 0.37 | 43 | 24 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 95.92 ± 0.28 | 45 | 31 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 95.83 ± 0.31 | 60 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 95.87 ± 0.25 | 51 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 95.72 ± 0.33 | 53 | 29 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 95.92 ± 0.26 | 56 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 95.80 ± 0.31 | 52 | 31 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 96.01 ± 0.23 | 63 | 78 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 95.86 ± 0.24 | 55 | 31 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 95.85 ± 0.29 | 70 | 48 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 95.81 ± 0.24 | 66 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 95.80 ± 0.28 | 68 | 98 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 95.82 ± 0.31 | 69 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 217857 | 95.92 ± 0.28 | 42 | 29 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 217857 | 95.84 ± 0.29 | 53 | 31 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 217857 | 95.83 ± 0.22 | 37 | 26 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 217857 | 95.78 ± 0.28 | 49 | 29 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 95.90 ± 0.26 | 42 | 29 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 95.80 ± 0.24 | 51 | 30 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 95.94 ± 0.15 | 55 | 39 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 95.81 ± 0.23 | 47 | 26 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 95.99 ± 0.20 | 53 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 95.87 ± 0.28 | 62 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 95.97 ± 0.15 | 85 | 181 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 95.92 ± 0.29 | 67 | 41 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 95.77 ± 0.35 | 60 | 41 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 95.88 ± 0.30 | 60 | 34 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 95.44 ± 0.11 | 56 | 40 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 95.73 ± 0.25 | 74 | 42 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 217857 | 95.90 ± 0.30 | 47 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 217857 | 95.89 ± 0.33 | 62 | 37 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 217857 | 95.88 ± 0.29 | 53 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 217857 | 95.85 ± 0.28 | 49 | 30 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 95.85 ± 0.25 | 46 | 32 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 95.86 ± 0.30 | 60 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 95.89 ± 0.28 | 44 | 30 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 95.88 ± 0.28 | 55 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 96.03 ± 0.27 | 78 | 52 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 95.95 ± 0.33 | 71 | 42 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 95.76 ± 0.29 | 67 | 62 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 95.88 ± 0.18 | 60 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 95.63 ± 0.39 | 61 | 40 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 95.81 ± 0.28 | 84 | 47 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 95.35 ± 0.24 | 57 | 91 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 95.60 ± 0.29 | 64 | 37 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 88.13 ± 5.95 | 39 | 23 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 91.92 ± 1.21 | 99 | 25 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=64-32 freeze=True | 11109 | 92.62 ± 0.59 | 158 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 92.02 ± 2.04 | 189 | 27 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 93.37 ± 0.25 | 158 | 27 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=64-32 freeze=True | 11497 | 93.60 ± 0.44 | 165 | 28 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 90.50 ± 3.03 | 159 | 26 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 93.45 ± 0.30 | 151 | 25 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=64-32 freeze=True | 12273 | 93.76 ± 0.47 | 154 | 27 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 92.16 ± 2.20 | 220 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 93.62 ± 0.48 | 204 | 30 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=64-32 freeze=True | 13825 | 93.69 ± 0.58 | 141 | 28 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=16 freeze=True | 11713 | 93.11 ± 0.46 | 204 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=32-16 freeze=True | 13281 | 93.69 ± 0.57 | 179 | 30 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=64-32 freeze=True | 16929 | 93.69 ± 0.53 | 140 | 28 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 90.93 ± 0.90 | 242 | 46 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 89.45 ± 4.61 | 58 | 40 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=64-32 freeze=True | 23877 | 92.16 ± 0.80 | 112 | 41 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 92.95 ± 0.67 | 162 | 42 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 93.28 ± 0.44 | 105 | 40 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=64-32 freeze=True | 24393 | 93.37 ± 0.44 | 102 | 42 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 90.19 ± 2.64 | 119 | 42 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 93.29 ± 0.63 | 134 | 42 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=64-32 freeze=True | 25425 | 93.57 ± 0.71 | 144 | 44 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 92.64 ± 1.27 | 182 | 43 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 93.71 ± 0.37 | 205 | 47 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=64-32 freeze=True | 27489 | 93.56 ± 0.49 | 123 | 43 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=16 freeze=True | 26401 | 93.20 ± 0.43 | 194 | 46 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=32-16 freeze=True | 27969 | 93.73 ± 0.49 | 157 | 46 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=64-32 freeze=True | 31617 | 94.03 ± 0.47 | 165 | 47 | **regra 1 EP** maior média |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=16 freeze=True | 59365 | 90.53 ± 2.12 | 131 | 47 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=32-16 freeze=True | 59973 | 92.35 ± 0.42 | 125 | 52 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=64-32 freeze=True | 61701 | 92.58 ± 0.51 | 157 | 59 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=16 freeze=True | 59945 | 91.18 ± 3.28 | 196 | 64 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=32-16 freeze=True | 60617 | 93.19 ± 0.23 | 177 | 65 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=64-32 freeze=True | 62473 | 93.46 ± 0.50 | 167 | 73 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=16 freeze=True | 61105 | 88.46 ± 4.12 | 79 | 76 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=32-16 freeze=True | 61905 | 93.33 ± 0.94 | 179 | 84 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=64-32 freeze=True | 64017 | 93.67 ± 0.46 | 127 | 86 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=16 freeze=True | 63425 | 93.15 ± 0.50 | 180 | 89 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=32-16 freeze=True | 64481 | 93.37 ± 0.51 | 130 | 90 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=64-32 freeze=True | 67105 | 93.52 ± 0.48 | 122 | 92 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=16 freeze=True | 68065 | 92.81 ± 1.14 | 171 | 97 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=32-16 freeze=True | 69633 | 93.59 ± 0.31 | 120 | 96 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=64-32 freeze=True | 73281 | 93.83 ± 0.30 | 152 | 94 |  |
