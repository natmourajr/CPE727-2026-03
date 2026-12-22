#!/bin/bash
# Fila da maquina1, etapa 3: reconstrução com pileup. Treino (blocos 0-7) com mu=250, teste (blocos 8-11) com mu=300.
# Divisão entre máquinas: maquina1 = zee 7, jets 6-7 (mu=250) + zee e jets 8-11 (mu=300); o resto do mu=250 fica na maquina2.
P=/workspaces/lorenzetti/production/trabalho-dl/prod.sh
bash $P reco zee  250 0 40 7 7
bash $P reco jets 250 0 40 6 7
bash $P reco zee  300 0 40 8 11
bash $P reco jets 300 0 40 8 11
