#!/bin/bash
# Fila extra da maquina2: +1 bloco de mb10 (40 eventos, semente 400003), para a biblioteca chegar a 160
# eventos de mb10 (decisão do Eraldo, 2026-11-08). Roda depois da fila pu_maquina2.
D=/workspaces/lorenzetti/production/trabalho-dl
bash $D/prod.sh sim mb10 3 3 40 40
