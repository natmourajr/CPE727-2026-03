#!/bin/bash
# Fila da maquina1, etapa 2: reconstrução sem pileup (mu=0) de Z->ee e da metade local dos jatos (blocos 6-11).
P=/workspaces/lorenzetti/production/trabalho-dl/prod.sh
bash $P reco zee  0 0 40
bash $P reco jets 0 0 40
