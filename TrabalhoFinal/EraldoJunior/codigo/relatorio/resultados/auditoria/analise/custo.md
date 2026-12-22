# Custo de inferência do gradient boosting (formato do custo de inferência das redes)

maquina3, 1 thread (OMP_NUM_THREADS = 1); mediana de 2000 chamadas (lote 1) e 50 (lote 1024). Comparações por candidato = soma das profundidades das folhas atingidas (média), o análogo das MACs de uma rede.

| Condição | Combinação | Árvores | Nós | Folhas | Comparações por candidato | scikit-learn, lote 1 (µs) | scikit-learn, lote 1024 (µs/RoI) |
|---|---|---|---|---|---|---|---|
| µ = 0, sem corte | 15 folhas, lr 0.05, 1000 it. | 1000 | 29000 | 15000 | 5496 | 27535 | 115.18 |
| µ = 0, 2σ | 63 folhas, lr 0.1, 300 it. | 300 | 33736 | 17018 | 4128 | 8507 | 57.19 |
| µ = 250 → 300, sem corte | 31 folhas, lr 0.1, 1000 it. | 1000 | 49446 | 25223 | 6702 | 27136 | 127.28 |
| µ = 250 → 300, 2σ | 31 folhas, lr 0.1, 1000 it. | 1000 | 51174 | 26087 | 6531 | 27513 | 126.09 |

Referência (custo das redes, mesma máquina): Baseline 100-5-1 com 505 MACs, PyTorch lote 1 114 µs, lote 1024 0.26 µs/RoI; demais redes em `relatorio/resultados/revisao/analise/custo/custo.json`.

