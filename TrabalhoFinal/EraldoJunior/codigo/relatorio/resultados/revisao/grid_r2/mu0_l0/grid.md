| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |
|---|---|---|---|---|---|---|
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=64 | 511 | 94.85 ± 1.25 | 231 | 35 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=128 | 511 | 93.29 ± 1.34 | 132 | 10 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=256 | 511 | 92.27 ± 0.37 | 68 | 3 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.0003 batch=1024 | 511 | 92.49 ± 0.41 | 125 | 2 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=64 | 511 | 95.81 ± 0.31 | 190 | 28 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=128 | 511 | 95.13 ± 1.35 | 190 | 15 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=256 | 511 | 93.62 ± 1.60 | 132 | 6 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.001 batch=1024 | 511 | 92.58 ± 0.27 | 69 | 1 | atual |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=64 | 511 | 95.95 ± 0.34 | 123 | 19 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=128 | 511 | 95.90 ± 0.36 | 145 | 10 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=256 | 511 | 95.85 ± 0.38 | 215 | 8 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.003 batch=1024 | 511 | 93.25 ± 0.85 | 106 | 1 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=64 | 511 | 96.14 ± 0.50 | 94 | 13 | **regra 1 EP** maior média |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=128 | 511 | 96.07 ± 0.42 | 107 | 8 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=256 | 511 | 95.95 ± 0.35 | 109 | 4 |  |
| Baseline (MLP 5, Micael) | hidden=5 lr=0.01 batch=1024 | 511 | 95.77 ± 0.61 | 180 | 3 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=64 | 521 | 95.83 ± 0.50 | 102 | 19 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=128 | 521 | 95.61 ± 0.42 | 113 | 10 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=256 | 521 | 95.56 ± 0.57 | 166 | 8 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.0003 batch=1024 | 521 | 94.76 ± 0.51 | 166 | 3 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=64 | 521 | 96.07 ± 0.63 | 74 | 14 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=128 | 521 | 96.00 ± 0.54 | 93 | 9 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=256 | 521 | 95.86 ± 0.45 | 119 | 6 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.001 batch=1024 | 521 | 95.46 ± 0.41 | 164 | 3 | atual |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=64 | 521 | 96.18 ± 0.62 | 55 | 10 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=128 | 521 | 96.12 ± 0.59 | 73 | 7 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=256 | 521 | 96.13 ± 0.49 | 83 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.003 batch=1024 | 521 | 95.79 ± 0.52 | 120 | 2 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=64 | 521 | 96.24 ± 0.70 | 57 | 11 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=128 | 521 | 96.27 ± 0.59 | 69 | 6 | **regra 1 EP** maior média |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=256 | 521 | 96.23 ± 0.59 | 81 | 4 |  |
| Baseline + BatchNorm | hidden=5 batchnorm=True lr=0.01 batch=1024 | 521 | 95.93 ± 0.56 | 60 | 1 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=64 | 8577 | 95.96 ± 0.32 | 115 | 27 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=128 | 8577 | 95.94 ± 0.34 | 147 | 21 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=256 | 8577 | 95.90 ± 0.33 | 210 | 16 |  |
| DeepNN | hidden=64-32 lr=0.0003 batch=1024 | 8577 | 93.90 ± 1.68 | 145 | 4 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=64 | 8577 | 96.39 ± 0.38 | 114 | 27 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=128 | 8577 | 96.19 ± 0.32 | 97 | 14 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=256 | 8577 | 96.14 ± 0.42 | 136 | 10 |  |
| DeepNN | hidden=64-32 lr=0.001 batch=1024 | 8577 | 95.94 ± 0.61 | 188 | 6 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=64 | 23297 | 96.27 ± 0.54 | 103 | 36 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=128 | 23297 | 96.12 ± 0.50 | 108 | 20 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=256 | 23297 | 96.05 ± 0.40 | 128 | 14 |  |
| DeepNN | hidden=128-64-32 lr=0.0003 batch=1024 | 23297 | 95.98 ± 0.41 | 221 | 13 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=64 | 23297 | 96.41 ± 0.45 | 82 | 28 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=128 | 23297 | 96.43 ± 0.48 | 86 | 15 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=256 | 23297 | 96.20 ± 0.46 | 90 | 11 |  |
| DeepNN | hidden=128-64-32 lr=0.001 batch=1024 | 23297 | 96.05 ± 0.34 | 129 | 7 | atual |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=64 | 67073 | 96.51 ± 0.47 | 90 | 43 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=128 | 67073 | 96.41 ± 0.44 | 99 | 30 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=256 | 67073 | 96.34 ± 0.46 | 135 | 26 |  |
| DeepNN | hidden=256-128-64 lr=0.0003 batch=1024 | 67073 | 96.06 ± 0.29 | 172 | 22 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=64 | 67073 | 96.61 ± 0.34 | 58 | 29 | **regra 1 EP** |
| DeepNN | hidden=256-128-64 lr=0.001 batch=128 | 67073 | 96.55 ± 0.39 | 74 | 23 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=256 | 67073 | 96.45 ± 0.42 | 77 | 15 |  |
| DeepNN | hidden=256-128-64 lr=0.001 batch=1024 | 67073 | 96.22 ± 0.45 | 111 | 15 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=64 | 216065 | 96.66 ± 0.43 | 73 | 74 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=128 | 216065 | 96.58 ± 0.37 | 89 | 55 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=256 | 216065 | 96.49 ± 0.36 | 90 | 40 |  |
| DeepNN | hidden=512-256-128 lr=0.0003 batch=1024 | 216065 | 96.44 ± 0.38 | 149 | 47 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=64 | 216065 | 96.67 ± 0.41 | 54 | 57 | maior média |
| DeepNN | hidden=512-256-128 lr=0.001 batch=128 | 216065 | 96.64 ± 0.41 | 72 | 47 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=256 | 216065 | 96.60 ± 0.40 | 72 | 34 |  |
| DeepNN | hidden=512-256-128 lr=0.001 batch=1024 | 216065 | 96.53 ± 0.41 | 102 | 30 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 3873 | 96.66 ± 0.45 | 79 | 8 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 3873 | 96.57 ± 0.51 | 82 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 3873 | 96.63 ± 0.44 | 62 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 3873 | 96.59 ± 0.39 | 65 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 96.68 ± 0.45 | 72 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 96.62 ± 0.54 | 100 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 96.66 ± 0.36 | 55 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 96.68 ± 0.38 | 71 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 96.69 ± 0.47 | 74 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 96.76 ± 0.39 | 117 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 96.58 ± 0.43 | 52 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 96.72 ± 0.46 | 73 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 96.67 ± 0.41 | 66 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 96.80 ± 0.36 | 129 | 6 | **regra 1 EP** maior média |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 96.54 ± 0.42 | 53 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 96.67 ± 0.35 | 62 | 2 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 3873 | 96.60 ± 0.39 | 80 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 3873 | 96.55 ± 0.44 | 107 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 3873 | 96.59 ± 0.35 | 66 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 3873 | 96.64 ± 0.38 | 91 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 96.64 ± 0.39 | 84 | 8 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 96.55 ± 0.46 | 114 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 96.63 ± 0.44 | 61 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 96.62 ± 0.44 | 68 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 96.59 ± 0.39 | 67 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 96.75 ± 0.48 | 129 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 96.60 ± 0.42 | 53 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 96.71 ± 0.42 | 76 | 3 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 96.56 ± 0.48 | 76 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 96.63 ± 0.46 | 109 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 96.40 ± 0.44 | 59 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 96.60 ± 0.41 | 79 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 3873 | 96.50 ± 0.39 | 95 | 9 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 3873 | 96.53 ± 0.44 | 150 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 3873 | 96.50 ± 0.42 | 71 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 3873 | 96.65 ± 0.42 | 113 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 3873 | 96.52 ± 0.37 | 85 | 8 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 3873 | 96.53 ± 0.39 | 131 | 5 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 3873 | 96.54 ± 0.46 | 87 | 9 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 3873 | 96.63 ± 0.48 | 90 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 3873 | 96.54 ± 0.39 | 90 | 8 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 3873 | 96.69 ± 0.45 | 144 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 3873 | 96.51 ± 0.44 | 71 | 7 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 3873 | 96.66 ± 0.54 | 91 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 3873 | 96.44 ± 0.52 | 82 | 9 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 3873 | 96.44 ± 0.45 | 110 | 4 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 3873 | 96.23 ± 0.39 | 56 | 6 |  |
| DeepNN + Regul. | hidden=32-16 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 3873 | 96.34 ± 0.52 | 66 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 8769 | 96.60 ± 0.46 | 49 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 8769 | 96.64 ± 0.47 | 73 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 8769 | 96.65 ± 0.47 | 39 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 8769 | 96.62 ± 0.53 | 49 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 96.67 ± 0.48 | 66 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 96.67 ± 0.42 | 68 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 96.61 ± 0.44 | 45 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 96.63 ± 0.45 | 56 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 96.75 ± 0.42 | 76 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 96.72 ± 0.45 | 74 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 96.60 ± 0.44 | 53 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 96.66 ± 0.46 | 65 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 96.64 ± 0.35 | 58 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 96.76 ± 0.42 | 69 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 96.51 ± 0.49 | 67 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 96.65 ± 0.39 | 59 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 8769 | 96.64 ± 0.45 | 67 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 8769 | 96.56 ± 0.46 | 85 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 8769 | 96.61 ± 0.31 | 52 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 8769 | 96.62 ± 0.49 | 61 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 96.66 ± 0.50 | 66 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 96.62 ± 0.46 | 78 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 96.64 ± 0.30 | 59 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 96.68 ± 0.42 | 66 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 96.67 ± 0.38 | 68 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 96.76 ± 0.43 | 102 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 96.58 ± 0.43 | 52 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 96.69 ± 0.48 | 68 | 4 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 96.56 ± 0.40 | 56 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 96.68 ± 0.41 | 99 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 96.42 ± 0.51 | 48 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 96.57 ± 0.40 | 57 | 3 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 8769 | 96.58 ± 0.49 | 90 | 11 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 8769 | 96.50 ± 0.39 | 94 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 8769 | 96.59 ± 0.44 | 59 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 8769 | 96.68 ± 0.36 | 80 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 8769 | 96.56 ± 0.49 | 80 | 10 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 8769 | 96.59 ± 0.39 | 110 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 8769 | 96.61 ± 0.41 | 58 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 8769 | 96.68 ± 0.46 | 88 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 8769 | 96.60 ± 0.31 | 73 | 9 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 8769 | 96.71 ± 0.43 | 120 | 8 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 8769 | 96.56 ± 0.44 | 62 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 8769 | 96.66 ± 0.47 | 75 | 5 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 8769 | 96.47 ± 0.45 | 58 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 8769 | 96.60 ± 0.40 | 105 | 6 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 8769 | 96.34 ± 0.35 | 58 | 7 |  |
| DeepNN + Regul. | hidden=64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 8769 | 96.51 ± 0.43 | 62 | 4 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 23745 | 96.67 ± 0.46 | 51 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 23745 | 96.70 ± 0.45 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 23745 | 96.64 ± 0.41 | 56 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 23745 | 96.61 ± 0.46 | 43 | 5 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 96.64 ± 0.45 | 43 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 96.68 ± 0.44 | 59 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 96.67 ± 0.44 | 62 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 96.67 ± 0.47 | 47 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 96.70 ± 0.41 | 62 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 96.68 ± 0.36 | 79 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 96.62 ± 0.43 | 57 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 96.67 ± 0.46 | 49 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 96.62 ± 0.44 | 67 | 14 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 96.70 ± 0.43 | 68 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 96.41 ± 0.48 | 38 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 96.68 ± 0.43 | 71 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 23745 | 96.67 ± 0.41 | 57 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 23745 | 96.60 ± 0.45 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 23745 | 96.65 ± 0.41 | 49 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 23745 | 96.64 ± 0.42 | 52 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 96.62 ± 0.36 | 51 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 96.65 ± 0.47 | 69 | 9 | atual |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 96.62 ± 0.37 | 60 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 96.62 ± 0.41 | 51 | 6 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 96.61 ± 0.36 | 53 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 96.69 ± 0.41 | 83 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 96.54 ± 0.52 | 49 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 96.68 ± 0.44 | 60 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 96.55 ± 0.44 | 58 | 12 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 96.62 ± 0.40 | 70 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 96.30 ± 0.42 | 46 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 96.55 ± 0.49 | 56 | 7 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 23745 | 96.60 ± 0.45 | 74 | 16 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 23745 | 96.55 ± 0.44 | 79 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 23745 | 96.64 ± 0.38 | 55 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 23745 | 96.64 ± 0.42 | 66 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 23745 | 96.55 ± 0.46 | 72 | 15 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 23745 | 96.60 ± 0.40 | 88 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 23745 | 96.55 ± 0.43 | 47 | 10 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 23745 | 96.68 ± 0.45 | 80 | 9 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 23745 | 96.53 ± 0.38 | 58 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 23745 | 96.67 ± 0.35 | 94 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 23745 | 96.55 ± 0.46 | 59 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 23745 | 96.63 ± 0.43 | 61 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 23745 | 96.53 ± 0.39 | 59 | 13 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 23745 | 96.56 ± 0.42 | 61 | 8 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 23745 | 96.33 ± 0.45 | 49 | 11 |  |
| DeepNN + Regul. | hidden=128-64-32 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 23745 | 96.54 ± 0.48 | 69 | 8 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 67969 | 96.63 ± 0.46 | 45 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 67969 | 96.66 ± 0.48 | 53 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 67969 | 96.60 ± 0.43 | 45 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 67969 | 96.64 ± 0.52 | 51 | 12 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 96.64 ± 0.45 | 58 | 19 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 96.72 ± 0.52 | 70 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 96.68 ± 0.43 | 61 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 96.68 ± 0.51 | 56 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 96.71 ± 0.46 | 72 | 24 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 96.71 ± 0.55 | 71 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 96.52 ± 0.46 | 53 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 96.67 ± 0.54 | 55 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 96.57 ± 0.44 | 64 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 96.65 ± 0.41 | 67 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 96.42 ± 0.40 | 55 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 96.56 ± 0.43 | 61 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 67969 | 96.56 ± 0.41 | 51 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 67969 | 96.69 ± 0.48 | 65 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 67969 | 96.57 ± 0.39 | 58 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 67969 | 96.63 ± 0.45 | 49 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 96.60 ± 0.42 | 52 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 96.71 ± 0.45 | 72 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 96.61 ± 0.43 | 71 | 23 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 96.67 ± 0.43 | 56 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 96.63 ± 0.42 | 62 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 96.70 ± 0.51 | 75 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 96.56 ± 0.46 | 63 | 22 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 96.64 ± 0.40 | 56 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 96.52 ± 0.50 | 61 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 96.60 ± 0.46 | 57 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 96.32 ± 0.53 | 52 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 96.51 ± 0.45 | 56 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 67969 | 96.56 ± 0.40 | 58 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 67969 | 96.58 ± 0.41 | 65 | 17 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 67969 | 96.55 ± 0.33 | 45 | 15 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 67969 | 96.64 ± 0.40 | 54 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 67969 | 96.59 ± 0.37 | 56 | 19 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 67969 | 96.60 ± 0.50 | 75 | 19 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 67969 | 96.58 ± 0.35 | 48 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 67969 | 96.64 ± 0.43 | 57 | 14 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 67969 | 96.58 ± 0.44 | 61 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 67969 | 96.63 ± 0.41 | 74 | 18 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 67969 | 96.54 ± 0.48 | 60 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 67969 | 96.64 ± 0.41 | 57 | 13 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 67969 | 96.44 ± 0.49 | 60 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 67969 | 96.59 ± 0.40 | 70 | 16 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 67969 | 96.27 ± 0.51 | 56 | 20 |  |
| DeepNN + Regul. | hidden=256-128-64 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 67969 | 96.40 ± 0.48 | 43 | 11 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=256 | 217857 | 96.68 ± 0.38 | 43 | 29 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.001 batch=1024 | 217857 | 96.67 ± 0.50 | 43 | 24 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=256 | 217857 | 96.61 ± 0.42 | 42 | 28 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0 lr=0.003 batch=1024 | 217857 | 96.57 ± 0.47 | 42 | 23 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 96.64 ± 0.44 | 52 | 36 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 96.65 ± 0.51 | 53 | 30 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 96.60 ± 0.37 | 46 | 31 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 96.66 ± 0.48 | 58 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 96.64 ± 0.44 | 49 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 96.72 ± 0.50 | 65 | 37 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 96.55 ± 0.45 | 61 | 43 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 96.75 ± 0.42 | 63 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 96.50 ± 0.46 | 69 | 48 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 96.64 ± 0.47 | 59 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 96.43 ± 0.56 | 74 | 131 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.1 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 96.47 ± 0.42 | 53 | 31 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=256 | 217857 | 96.68 ± 0.40 | 50 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.001 batch=1024 | 217857 | 96.73 ± 0.43 | 54 | 32 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=256 | 217857 | 96.67 ± 0.41 | 50 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0 lr=0.003 batch=1024 | 217857 | 96.65 ± 0.50 | 56 | 34 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 96.69 ± 0.39 | 57 | 39 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 96.66 ± 0.43 | 46 | 29 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 96.62 ± 0.41 | 58 | 39 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 96.72 ± 0.45 | 67 | 39 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 96.63 ± 0.45 | 56 | 39 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 96.67 ± 0.45 | 67 | 40 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 96.55 ± 0.45 | 58 | 40 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 96.63 ± 0.48 | 65 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 96.43 ± 0.42 | 56 | 39 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 96.61 ± 0.40 | 61 | 36 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 96.22 ± 0.41 | 46 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.3 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 96.41 ± 0.40 | 54 | 32 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=256 | 217857 | 96.61 ± 0.38 | 48 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.001 batch=1024 | 217857 | 96.61 ± 0.41 | 64 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=256 | 217857 | 96.60 ± 0.40 | 57 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0 lr=0.003 batch=1024 | 217857 | 96.60 ± 0.39 | 55 | 34 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=256 | 217857 | 96.60 ± 0.43 | 66 | 45 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.001 batch=1024 | 217857 | 96.59 ± 0.43 | 61 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=256 | 217857 | 96.57 ± 0.53 | 52 | 37 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.0001 lr=0.003 batch=1024 | 217857 | 96.64 ± 0.46 | 60 | 36 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=256 | 217857 | 96.59 ± 0.40 | 62 | 43 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.001 batch=1024 | 217857 | 96.61 ± 0.41 | 60 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=256 | 217857 | 96.54 ± 0.41 | 50 | 35 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.001 lr=0.003 batch=1024 | 217857 | 96.61 ± 0.38 | 63 | 38 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=256 | 217857 | 96.42 ± 0.48 | 58 | 40 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.001 batch=1024 | 217857 | 96.52 ± 0.46 | 57 | 33 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=256 | 217857 | 96.22 ± 0.48 | 51 | 36 |  |
| DeepNN + Regul. | hidden=512-256-128 batchnorm=True dropout=0.5 weight_decay=0.01 lr=0.003 batch=1024 | 217857 | 96.39 ± 0.47 | 55 | 33 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=16 freeze=True | 8773 | 88.44 ± 2.54 | 130 | 26 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=32-16 freeze=True | 9381 | 93.03 ± 0.77 | 280 | 32 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=4 head=64-32 freeze=True | 11109 | 93.05 ± 1.79 | 218 | 31 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=16 freeze=True | 8969 | 91.98 ± 0.51 | 192 | 27 | atual |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=32-16 freeze=True | 9641 | 93.12 ± 1.22 | 174 | 27 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=8 head=64-32 freeze=True | 11497 | 94.14 ± 0.69 | 220 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=16 freeze=True | 9361 | 92.46 ± 2.38 | 222 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=32-16 freeze=True | 10161 | 94.02 ± 0.50 | 155 | 28 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=16 head=64-32 freeze=True | 12273 | 94.79 ± 0.53 | 197 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=16 freeze=True | 10145 | 93.60 ± 0.20 | 266 | 30 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=32-16 freeze=True | 11201 | 93.63 ± 1.31 | 134 | 27 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=32 head=64-32 freeze=True | 13825 | 94.77 ± 0.51 | 199 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=16 freeze=True | 11713 | 93.81 ± 0.65 | 206 | 29 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=32-16 freeze=True | 13281 | 94.64 ± 0.45 | 193 | 30 |  |
| AutoEncoder + Classificador | encoder=64-32 latent=64 head=64-32 freeze=True | 16929 | 94.82 ± 0.57 | 164 | 30 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=16 freeze=True | 21541 | 90.71 ± 1.19 | 188 | 44 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=32-16 freeze=True | 22149 | 90.76 ± 1.30 | 78 | 40 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=4 head=64-32 freeze=True | 23877 | 93.04 ± 1.02 | 214 | 47 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=16 freeze=True | 21865 | 92.33 ± 1.81 | 197 | 44 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=32-16 freeze=True | 22537 | 93.96 ± 0.82 | 184 | 45 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=8 head=64-32 freeze=True | 24393 | 94.56 ± 0.83 | 213 | 47 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=16 freeze=True | 22513 | 92.22 ± 4.31 | 211 | 44 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=32-16 freeze=True | 23313 | 94.86 ± 0.53 | 248 | 47 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=16 head=64-32 freeze=True | 25425 | 94.99 ± 0.58 | 170 | 45 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=16 freeze=True | 23809 | 93.59 ± 0.78 | 219 | 45 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=32-16 freeze=True | 24865 | 94.85 ± 0.61 | 237 | 46 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=32 head=64-32 freeze=True | 27489 | 95.03 ± 0.79 | 185 | 45 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=16 freeze=True | 26401 | 93.75 ± 0.41 | 229 | 48 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=32-16 freeze=True | 27969 | 94.86 ± 0.67 | 233 | 50 |  |
| AutoEncoder + Classificador | encoder=128-64 latent=64 head=64-32 freeze=True | 31617 | 95.32 ± 0.46 | 249 | 49 | **regra 1 EP** |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=16 freeze=True | 59365 | 90.56 ± 2.15 | 119 | 44 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=32-16 freeze=True | 59973 | 92.55 ± 0.71 | 116 | 47 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=4 head=64-32 freeze=True | 61701 | 93.40 ± 0.80 | 177 | 53 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=16 freeze=True | 59945 | 91.90 ± 3.40 | 201 | 63 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=32-16 freeze=True | 60617 | 94.43 ± 0.88 | 208 | 67 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=8 head=64-32 freeze=True | 62473 | 95.14 ± 0.55 | 242 | 69 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=16 freeze=True | 61105 | 92.06 ± 2.56 | 192 | 69 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=32-16 freeze=True | 61905 | 93.96 ± 1.82 | 211 | 91 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=16 head=64-32 freeze=True | 64017 | 95.53 ± 0.66 | 277 | 96 | maior média |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=16 freeze=True | 63425 | 92.44 ± 2.03 | 160 | 86 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=32-16 freeze=True | 64481 | 94.44 ± 0.82 | 195 | 90 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=32 head=64-32 freeze=True | 67105 | 95.19 ± 0.56 | 256 | 93 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=16 freeze=True | 68065 | 92.90 ± 2.01 | 156 | 95 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=32-16 freeze=True | 69633 | 95.12 ± 0.90 | 232 | 103 |  |
| AutoEncoder + Classificador | encoder=256-128 latent=64 head=64-32 freeze=True | 73281 | 95.32 ± 0.42 | 211 | 102 |  |
