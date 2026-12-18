#!/bin/bash
# Fila da maquina2, etapa 3: refaz as bibliotecas de minbias (bloco 0) com --save-all-hits e mede o custo do pileup.
D=/workspaces/lorenzetti/production/trabalho-dl
bash $D/prod.sh sim mb10 0 0 40 40
bash $D/prod.sh sim mb1  0 0 80 40
bash $D/bench_pu.sh
