# Curvas de aprendizado (revisão, item 4)

Perda (BCE com o peso de classe do treino) e SP máximo, no fold de treino e no de validação, ao fim de cada época, em modo de avaliação; 300 épocas sem parada antecipada; 5 folds × 1 inicialização. "Parada" = época em que a paciência de 25 do protocolo encerraria; "melhor" = época do maior SP de validação até ali. Lacuna = treino − validação na melhor época (SP) e validação − treino (perda).

| Condição | Modelo | Melhor época | Parada | SP treino / val na melhor (lacuna) | Perda treino / val na melhor (lacuna) | Lacuna de SP na época 300 | Perda val: mín → época 300 |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | Baseline | 69 | 94 | 93,37 / 93,74 (-0,37) | 0.322 / 0.323 (+0.001) | -0,15 | 0.138 (época 300) → 0.138 |
| µ = 0, sem corte | Baseline + BN | 55 | 80 | 94,64 / 94,78 (-0,15) | 0.170 / 0.173 (+0.003) | +1,01 | 0.108 (época 284) → 0.124 |
| µ = 0, sem corte | DeepNN | 69 | 94 | 95,11 / 95,00 (+0,11) | 0.102 / 0.108 (+0.006) | +0,78 | 0.106 (época 132) → 0.109 |
| µ = 0, sem corte | DeepNN + Regul. (BN + dropout + L2) | 33 | 58 | 96,43 / 95,84 (+0,59) | 0.079 / 0.097 (+0.018) | +3,91 | 0.094 (época 49) → 0.158 |
| µ = 0, 2σ | Baseline | 44 | 69 | 92,30 / 92,58 (-0,28) | 0.373 / 0.374 (+0.001) | -0,16 | 0.141 (época 300) → 0.141 |
| µ = 0, 2σ | Baseline + BN | 139 | 164 | 95,47 / 95,46 (+0,01) | 0.129 / 0.134 (+0.005) | +0,48 | 0.100 (época 290) → 0.108 |
| µ = 0, 2σ | DeepNN | 104 | 129 | 96,04 / 96,05 (-0,01) | 0.089 / 0.093 (+0.004) | +0,60 | 0.091 (época 181) → 0.093 |
| µ = 0, 2σ | DeepNN + Regul. (BN + dropout + L2) | 44 | 69 | 96,93 / 96,65 (+0,28) | 0.075 / 0.086 (+0.012) | +1,75 | 0.080 (época 153) → 0.096 |
| µ = 250 → 300, sem corte | Baseline | 128 | 148 | 84,33 / 84,78 (-0,45) | 0.375 / 0.377 (+0.003) | +0,19 | 0.247 (época 300) → 0.247 |
| µ = 250 → 300, sem corte | Baseline + BN | 53 | 78 | 88,06 / 87,86 (+0,20) | 0.246 / 0.254 (+0.008) | +3,41 | 0.221 (época 199) → 0.238 |
| µ = 250 → 300, sem corte | DeepNN | 77 | 102 | 88,38 / 87,89 (+0,49) | 0.203 / 0.216 (+0.013) | +2,81 | 0.212 (época 223) → 0.217 |
| µ = 250 → 300, sem corte | DeepNN + Regul. (BN + dropout + L2) | 44 | 69 | 94,25 / 89,14 (+5,11) | 0.114 / 0.214 (+0.101) | +12,07 | 0.199 (época 29) → 0.416 |
| µ = 250 → 300, 2σ | Baseline | 70 | 90 | 83,26 / 84,01 (-0,74) | 0.428 / 0.429 (+0.001) | +0,19 | 0.246 (época 300) → 0.246 |
| µ = 250 → 300, 2σ | Baseline + BN | 63 | 88 | 88,99 / 88,65 (+0,34) | 0.237 / 0.245 (+0.008) | +2,66 | 0.206 (época 210) → 0.230 |
| µ = 250 → 300, 2σ | DeepNN | 79 | 104 | 89,23 / 88,96 (+0,28) | 0.192 / 0.203 (+0.011) | +1,69 | 0.195 (época 255) → 0.197 |
| µ = 250 → 300, 2σ | DeepNN + Regul. (BN + dropout + L2) | 23 | 48 | 91,11 / 89,79 (+1,33) | 0.170 / 0.196 (+0.027) | +11,75 | 0.187 (época 28) → 0.407 |
