#!/bin/bash
# Fila da maquina2, etapa 2: mede o custo do pileup (bench_pu.sh) e depois reconstrói sem pileup (mu=0)
# a metade local dos jatos (blocos 0-5).
D=/workspaces/lorenzetti/production/trabalho-dl
bash $D/bench_pu.sh
bash $D/prod.sh reco jets 0 0 40
