#!/bin/bash
# Fila da maquina2: bibliotecas de minbias (a parte mais cara), depois metade dos jatos.
P=/workspaces/lorenzetti/production/trabalho-dl/prod.sh
bash $P sim mb10 0 0 40 40     # 40 eventos com 10 interações/BC (1 evento por thread)
bash $P sim mb1  0 0 80 40     # 80 eventos com 1 interação/BC
bash $P sim jets 0 5 500 40    # jatos, blocos 0-5 (3000 eventos)
