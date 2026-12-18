#!/bin/bash
# Fila da maquina2, etapa 3: reconstrução com pileup, parte de treino (mu=250): zee 0-6 e jets 0-5.
P=/workspaces/lorenzetti/production/trabalho-dl/prod.sh
bash $P reco zee  250 0 40 0 6
bash $P reco jets 250 0 40 0 5
